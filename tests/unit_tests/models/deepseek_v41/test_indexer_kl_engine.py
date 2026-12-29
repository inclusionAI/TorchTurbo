"""Four-rank acceptance for the Engine/LLaMA-Factory SFT loss contract."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, LossChunkConfig, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.models.deepseek_v41.model import bind_indexer_step_tokens
from torchturbo.ops import OpPolicy
from torchturbo.parallel import FSDPParallelPlan

if __package__:
    from .helpers import make_fixture
else:
    from helpers import make_fixture


CASES = {
    "native": (1, 1, False, 0.0, False, False),
    "off": (1, 1, True, 0.0, False, False),
    "on": (1, 1, True, 0.25, False, False),
    "split": (1, 1, True, 0.25, True, False),
    "chunked": (1, 1, True, 0.25, True, True),
    "ignored": (1, 1, True, 0.25, True, False),
    "ignored_chunked": (1, 1, True, 0.25, True, True),
    "sp2": (2, 2, True, 0.25, True, False),
    "sp4": (4, 1, True, 0.25, False, False),
    "short_sp1": (1, 1, True, 0.25, False, False),
    "short_sp4": (4, 1, True, 0.25, False, False),
}


def _batches(device: torch.device, split: bool, short: bool) -> list[dict]:
    rows = (list(range(4, 13)), list(range(17, 24)))
    labels = [list(row) for row in rows]
    for target in labels:
        target[0], target[-2] = -100, -100

    def batch(tokens, supervision, boundaries):
        sizes = [right - left for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)]
        cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
        return {
            "input_ids": torch.tensor([tokens], device=device),
            "labels": torch.tensor([supervision], device=device),
            "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
            "max_length_q": max(sizes), "max_length_k": max(sizes),
        }

    if short:
        return [batch([4, 5, 6, 7, 8], [-100, 5, 6, 7, 8], [0, 5])]
    if split:
        return [batch(row, target, [0, len(row)]) for row, target in zip(rows, labels, strict=True)]
    return [batch(rows[0] + rows[1], labels[0] + labels[1], [0, len(rows[0]), sum(map(len, rows))])]


def exercise(root: Path, case: str, device: torch.device) -> None:
    from torchturbo.adapters.llamafactory_v0.trainer import TorchTurboTrainerBase

    sp, ep, fusion, coeff, split, chunked = CASES[case]
    rank = dist.get_rank()
    source = root / "source"
    if rank == 0 and case == "native" and not source.exists():
        make_fixture(source, wide=True)
    dist.barrier()
    config = DeepseekV41Config.from_pretrained(source)
    config.text_config.indexer_kl_loss_coeff = coeff
    engine = TorchTurboEngine(EngineConfig(
        # The 128-wide fixture is too narrow for CANN CSA2.
        ops=OpsConfig(
            policy=OpPolicy.AUTO if fusion else OpPolicy.NATIVE,
            overrides={"csa2_compressor": "torch_csa2_compressor"},
        ),
        parallel_plan=FSDPParallelPlan(sp_size=sp, ep_size=ep),
        activation_checkpointing=ActivationCheckpointingConfig(enabled=True),
        loss_chunk=LossChunkConfig(enabled=chunked, chunk_size=4),
        use_deterministic_algorithms=True,
    ))
    model = engine.prepare_model(str(source), init_kwargs={"config": config})
    if coeff:
        bind_indexer_step_tokens(engine)
    model.train()
    optimizer = engine.prepare_optimizer(torch.optim.SGD, lr=0.01, weight_decay=0.0)
    parameters = dict(model.named_parameters())
    indexer = {name: p for name, p in parameters.items() if ".indexer." in name}
    assert indexer and all(p.requires_grad == bool(coeff) for p in indexer.values())
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all((id(p) in optimized) == bool(coeff) for p in indexer.values())
    observed = {name: parameters[name] for name in (
        "head.weight", "layers.1.attn.compressor.wkv.weight", "layers.1.engram.wkv.weight",
    )}
    if coeff:
        observed.update(indexer)

    def full_cpu(tensor):
        if isinstance(tensor, DTensor):
            tensor = tensor.full_tensor()
        return tensor.detach().cpu().clone()

    before = {name: full_cpu(p) for name, p in observed.items()}
    short = case.startswith("short_")
    batches = _batches(device, split, short)
    if case.startswith("ignored"):
        # Halve supervised tokens from 12 to 6 for an exact power-of-two scale change in BF16.
        batches[0]["labels"][:, 1:7] = -100
    supervised = [int(values["labels"].ne(-100).sum()) for values in batches]
    expected = [1, 5] if case.startswith("ignored") else [7, 5]
    assert supervised == ([4] if short else expected if split else [12])
    adapter = SimpleNamespace(
        _engine=lambda: engine,
        args=SimpleNamespace(average_tokens_across_devices=True, world_size=dist.get_world_size()),
        current_gradient_accumulation_steps=len(batches),
    )
    # The adapter counts the whole unsliced batch on every SP replica.
    count = torch.tensor(sum(supervised), device=device)
    dist.all_reduce(count)
    token_count = int(count)
    head = model.get_lm_head()
    assert head.weight.dtype == torch.float32
    projections, denominators = [], []
    linear = torch.nn.functional.linear
    prepare = engine.backend._prepare_loss_labels

    def observe(input, weight, bias=None):
        result = linear(input, weight, bias)
        if weight is head.weight:
            assert input.dtype == weight.dtype == result.dtype == torch.bfloat16
            projections.append((input.numel() // input.size(-1), str(input.dtype), str(weight.dtype), str(result.dtype)))
        return result

    def labels(*args, **kwargs):
        result = prepare(*args, **kwargs)
        denominators.append(float(result[1][0]))
        return result

    output_logits = []
    main_losses = []
    for batch in batches:
        with (
            patch("torch.nn.functional.linear", observe),
            patch.object(engine.backend, "_prepare_loss_labels", labels),
        ):
            loss, output = TorchTurboTrainerBase._compute_causal_lm_loss(
                adapter, model, batch, return_outputs=True, num_items_in_batch=token_count,
            )
        assert output.main_loss.dtype == torch.float32
        assert denominators[-1] == sum(supervised)
        torch.testing.assert_close(loss.detach(), output.main_loss, atol=0, rtol=0)
        assert "auxiliary_loss_sum" not in output
        loss.backward()
        main_losses.append(output.main_loss)
        if not chunked:
            logits = output.logits.detach().contiguous()
            if sp > 1:
                group = engine.get_sp_info()["sp_group"]
                parts = [torch.empty_like(logits) for _ in range(sp)]
                dist.all_gather(parts, logits, group=group)
                logits = torch.cat(parts, dim=1)
            output_logits.append(logits[:, :batch["input_ids"].size(1)].cpu())
    assert len(denominators) == len(batches)
    if chunked:
        assert [p[0] for p in projections] == [4, 4, 1, 4, 3]
    else:
        assert len(projections) == len(batches)
    if not coeff:
        assert all(p.grad is None for p in indexer.values())
    engine.clip_grad_norm_(model.parameters(), max_norm=1e6)
    gradients = {name: full_cpu(p.grad) for name, p in observed.items()}
    assert all(torch.isfinite(grad).all() for grad in gradients.values())
    if coeff:
        assert all(torch.count_nonzero(gradients[name]) for name in indexer), [
            name for name in indexer if not torch.count_nonzero(gradients[name])
        ]
    optimizer.step()
    updates = {name: full_cpu(p) - before[name] for name, p in observed.items()}
    main_loss = sum(main_losses)
    if sp > 1:
        dist.all_reduce(main_loss, group=engine.get_sp_info()["sp_group"])
        main_loss.div_(sp)
    torch.save({
        "projections": projections, "denominators": denominators, "global_with_sp": token_count,
        "global_tokens": token_count // sp,
        "rank": rank, "main": main_loss.cpu(),
        "logits": torch.cat(output_logits, dim=1) if output_logits else None,
        "gradients": gradients, "updates": updates, "supervised": supervised,
    }, root / f"{case}-rank{rank}.pt")


def compare(root: Path, world_size: int) -> None:
    results = []
    for rank in range(world_size):
        rows = {case: torch.load(root / f"{case}-rank{rank}.pt", weights_only=True) for case in CASES}
        for case, row in rows.items():
            assert row["rank"] == rank, (case, rank, row["rank"])
            assert row["gradients"].keys() == row["updates"].keys(), (case, rank)
            if CASES[case][3]:
                assert any(
                    torch.count_nonzero(delta) for name, delta in row["updates"].items() if ".indexer." in name
                ), (case, rank, "No Indexer update")
        # A changed CE mask affects only the global divisor for Indexer gradients.
        for name, grad in rows["split"]["gradients"].items():
            if ".indexer." in name:
                torch.testing.assert_close(
                    grad * rows["split"]["global_tokens"],
                    rows["ignored"]["gradients"][name] * rows["ignored"]["global_tokens"],
                    atol=1e-5, rtol=0.03,
                )
        for first, second in (("native", "off"), ("on", "off"), ("on", "split"),
                              ("on", "chunked"), ("split", "chunked"), ("ignored", "ignored_chunked"),
                              ("on", "sp2"), ("on", "sp4"),
                              ("short_sp1", "short_sp4")):
            expected, actual = rows[first], rows[second]
            errors = {}
            pairs = {"main": (actual["main"], expected["main"], 3e-3)}
            if actual["logits"] is not None:
                pairs["logits"] = (actual["logits"], expected["logits"], 1e-2)
            for kind, atol in (("gradients", 5e-3), ("updates", 5e-5)):
                names = expected[kind].keys()
                if (first, second) == ("on", "off"):
                    names = {name for name in names if ".indexer." not in name}
                assert names == actual[kind].keys(), (rank, first, second, kind, names ^ actual[kind].keys())
                for name in sorted(names):
                    pairs[f"{kind}.{name}"] = actual[kind][name], expected[kind][name], atol
            for name, (value, ref, atol) in pairs.items():
                try:
                    if first == "on" and second == "off":
                        torch.testing.assert_close(value, ref, atol=0, rtol=0)
                    else:
                        torch.testing.assert_close(value, ref, atol=atol, rtol=0.1)
                except AssertionError as exc:
                    raise AssertionError(f"{rank=} {first=} {second=} {name=} {exc}") from exc
                errors[name] = (value - ref).abs().max().item()
            if second not in ("native", "off"):
                for name, ref in expected["gradients"].items():
                    if ".indexer." in name:
                        norm = actual["gradients"][name].float().norm()
                        torch.testing.assert_close(norm, ref.float().norm(), atol=1e-8, rtol=0.1)
            results.append({"rank": rank, "reference": first, "candidate": second, "max_abs": errors})
    (root / "kl-comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", choices=(*CASES, "compare"), required=True)
    opts = parser.parse_args()
    if opts.case == "compare":
        compare(opts.root, 4)
    else:
        import acl  # noqa: F401 -- Verify the selected process environment.
        import torch_npu  # noqa: F401 -- Register the NPU backend.

        device_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(device_rank)
        dist.init_process_group("hccl", timeout=timedelta(seconds=120))
        try:
            exercise(opts.root, opts.case, torch.device("npu", device_rank))
        finally:
            dist.destroy_process_group()
