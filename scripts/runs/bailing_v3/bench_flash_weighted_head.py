import argparse
import json
import math
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from torchturbo.models.modules.loss import chunk_loss
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import get_device_runtime

parser = argparse.ArgumentParser(description="Check CUDA chunk loss and an optional weighted CE prototype.")
parser.add_argument("--flash", action="store_true", help="Compare native and experimental CE at chunk 512")
parser.add_argument("--model", type=Path, required=True, help="Local Ling-3.0-tiny model snapshot")
parser.add_argument("--candidate-chunk", type=int, choices=(256, 512), default=512)
parser.add_argument("--unweighted", action="store_true", help="Omit token weights for binary label masks")
args = parser.parse_args()
if args.flash and (args.unweighted or args.candidate_chunk != 512):
    parser.error("--flash requires weighted loss and chunk 512")
device = "cuda"
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(0.25, 0)

get_or_create_ops(device_runtime=get_device_runtime())
torch.manual_seed(71)
model = args.model
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
with safe_open(model / index["lm_head.weight"], framework="pt", device="cpu") as source:
    weight = source.get_tensor("lm_head.weight")
    weight = weight.to(device=device, dtype=torch.bfloat16)
weight.requires_grad_(True)
vocab, width = weight.shape
print(f"HEAD_SHAPE device={device} vocab={vocab} hidden={width}", flush=True)


def apply_chunk(hidden: torch.Tensor, labels: torch.Tensor, scale: torch.Tensor, chunk: int) -> tuple[float, float, int]:
    hidden.grad = None
    weight.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    value, _ = chunk_loss(
        [hidden], [labels], lm_head=weight, normalizers=[(labels != -100).sum()],
        loss_scaling_factors=[1.0], detach_weights=[False],
        loss_scale=None if args.unweighted else [scale], chunk_size=chunk,
    )
    value.backward()
    torch.cuda.synchronize()
    return float(value.detach()), time.perf_counter() - start, torch.cuda.max_memory_allocated()


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    error = norm = 0.0
    for a, b in zip(actual.split(2048), reference.split(2048), strict=True):
        a, b = a.float(), b.float()
        error += (a - b).square().sum().item()
        norm += b.square().sum().item()
    return math.sqrt(error) / (math.sqrt(norm) + 1e-8)


def _experimental_ce(provider, logits, labels, *, reduction="sum", ignore_index=-100):
    global flash_calls
    if reduction == "none":
        flash_calls += 1
        values, _ = cross_entropy_loss(logits, labels, ignore_index=ignore_index)
        return values
    return native(provider, logits, labels, reduction=reduction, ignore_index=ignore_index)


if args.flash:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
    from torchturbo.ops.providers.cuda.cross_entropy_loss import FlashAttnCrossEntropyLoss

    native = FlashAttnCrossEntropyLoss.__call__

for length in (2048, 4096):
    hidden = torch.randn(1, length, width, dtype=torch.bfloat16, device=device).requires_grad_()
    labels = torch.randint(vocab, (1, length), device=device)
    labels[:, ::4] = -100
    scale = (labels != -100).float()
    scale[:, 1::7] *= 0.5
    flash_calls = 0

    def measure(arm: str) -> tuple[float, float, int]:
        if arm == "flash":
            with patch.object(FlashAttnCrossEntropyLoss, "__call__", _experimental_ce):
                return apply_chunk(hidden, labels, scale, 512)
        return apply_chunk(hidden, labels, scale, int(arm))

    arms = ("512", "flash") if args.flash else ("1024", str(args.candidate_chunk))
    runs = {arm: [] for arm in arms}
    for arm in arms:
        for _ in range(3):
            measure(arm)
    for repeat in range(6):
        for arm in (arms if repeat % 2 == 0 else arms[::-1]):
            runs[arm].append(measure(arm))

    expected_loss, _, _ = measure(arms[0])
    expected_hidden = hidden.grad.cpu()
    expected_weight = weight.grad.cpu()
    actual_loss, _, _ = measure(arms[1])
    if args.flash and not flash_calls:
        raise RuntimeError("The experimental operation was not reached.")
    errors = {
        "relative_loss_error": abs(actual_loss - expected_loss) / (abs(expected_loss) + 1e-8),
        "hidden_gradient_relative_l2": relative_l2(hidden.grad.cpu(), expected_hidden),
        "head_gradient_relative_l2": relative_l2(weight.grad.cpu(), expected_weight),
    }
    if not (errors["relative_loss_error"] <= 0.01 and all(value <= 0.05 for value in errors.values())):
        raise RuntimeError(f"Parity failed: {errors}")
    print(json.dumps({"length": length, "arms": arms, **errors}), flush=True)
    for arm, rows in runs.items():
        print(json.dumps({
            "length": length, "arm": arm, "repeats": len(rows),
            "median_ms": 1000 * statistics.median(row[1] for row in rows),
            "peak_allocated_bytes": max(row[2] for row in rows),
        }), flush=True)
