"""Four-rank acceptance for the Engine/LLaMA-Factory SFT loss contract."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig, LossChunkConfig, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config
from torchturbo.ops import OpPolicy
from torchturbo.parallel import FSDPParallelPlan

from .test_host_engram_engine import make_fixture


CASES = {
    "native": (1, 1, False, 0.0, False, False),
    "off": (1, 1, True, 0.0, False, False),
    "on": (1, 1, True, 0.25, False, False),
    "split": (1, 1, True, 0.25, True, False),
    "chunked": (1, 1, True, 0.25, True, True),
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


def exercise(root: Path, case: str, local_rank: int) -> None:
    from torchturbo.adapters.llamafactory_v0.trainer import TorchTurboTrainerBase

    sp, ep, fusion, coeff, split, chunked = CASES[case]
    rank = dist.get_rank()
    device = torch.device("npu", local_rank)
    source = root / "source"
    if rank == 0 and case == "native" and not source.exists():
        make_fixture(source, wide=True)
    dist.barrier()
    config = DeepseekV41Config.from_pretrained(source)
    config.text_config.indexer_kl_loss_coeff = coeff
    config.text_config.engram_host_offload = fusion
    engine = TorchTurboEngine(EngineConfig(
        ops=OpsConfig(policy=OpPolicy.AUTO if fusion else OpPolicy.NATIVE),
        parallel_plan=FSDPParallelPlan(sp_size=sp, ep_size=ep),
        activation_checkpointing=ActivationCheckpointingConfig(enabled=True),
        loss_chunk=LossChunkConfig(enabled=chunked),
        use_deterministic_algorithms=True,
    ))
    model = engine.prepare_model(str(source), init_kwargs={"config": config})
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
    supervised = [int(values["labels"].ne(-100).sum()) for values in batches]
    assert supervised == ([4] if short else [7, 5] if split else [12])
    adapter = SimpleNamespace(_engine=lambda: engine, current_gradient_accumulation_steps=len(batches))
    # The adapter counts the whole unsliced batch on every SP replica.
    token_count = sum(supervised) * dist.get_world_size()
    output_logits = []
    main_losses, auxiliary_losses = [], []
    for batch in batches:
        loss, output = TorchTurboTrainerBase._compute_causal_lm_loss(
            adapter, model, batch, return_outputs=True, num_items_in_batch=token_count,
        )
        auxiliary = loss.detach() - output.main_loss
        if coeff:
            assert torch.isfinite(auxiliary)
            assert getattr(output, "sft_auxiliary_loss_sum", None) is None
            assert "sft_auxiliary_loss_sum" not in output
        else:
            torch.testing.assert_close(auxiliary, torch.zeros_like(auxiliary), rtol=0, atol=0)
        loss.backward()
        main_losses.append(output.main_loss)
        auxiliary_losses.append(auxiliary)
        if not chunked:
            logits = output.logits.detach().contiguous()
            if sp > 1:
                group = engine.get_sp_info()["sp_group"]
                parts = [torch.empty_like(logits) for _ in range(sp)]
                dist.all_gather(parts, logits, group=group)
                logits = torch.cat(parts, dim=1)
            output_logits.append(logits[:, :batch["input_ids"].size(1)].cpu())
    if not coeff:
        assert all(p.grad is None for p in indexer.values())
    engine.backend.clip_grad_norm_(model.parameters(), max_norm=1e6)
    gradients = {name: full_cpu(p.grad) for name, p in observed.items()}
    assert all(torch.isfinite(grad).all() for grad in gradients.values())
    if coeff:
        assert all(torch.count_nonzero(gradients[name]) for name in indexer), [
            name for name in indexer if not torch.count_nonzero(gradients[name])
        ]
    optimizer.step()
    updates = {name: full_cpu(p) - before[name] for name, p in observed.items()}
    main_loss, auxiliary_loss = sum(main_losses), sum(auxiliary_losses)
    if sp > 1:
        for value in (main_loss, auxiliary_loss):
            dist.all_reduce(value, group=engine.get_sp_info()["sp_group"])
            value.div_(sp)
    torch.save({
        "rank": rank, "main": main_loss.cpu(), "aux": auxiliary_loss.cpu(),
        "logits": torch.cat(output_logits, dim=1) if output_logits else None,
        "gradients": gradients, "updates": updates, "supervised": supervised,
    }, root / f"{case}-rank{rank}.pt")


def compare(root: Path, world_size: int) -> None:
    results = []
    for rank in range(world_size):
        rows = {case: torch.load(root / f"{case}-rank{rank}.pt", weights_only=True) for case in CASES}
        for first, second in (("native", "off"), ("on", "off"), ("on", "split"),
                              ("on", "chunked"), ("on", "sp2"), ("on", "sp4"),
                              ("short_sp1", "short_sp4")):
            expected, actual = rows[first], rows[second]
            errors = {}
            pairs = {"main": (actual["main"], expected["main"], 3e-3)}
            if actual["logits"] is not None:
                pairs["logits"] = (actual["logits"], expected["logits"], 1e-2)
            if second not in ("native", "off"):
                pairs["aux"] = (actual["aux"], expected["aux"], 1e-6)
            for kind, atol in (("gradients", 5e-3), ("updates", 5e-5)):
                for name in expected[kind].keys() & actual[kind].keys():
                    pairs[f"{kind}.{name}"] = actual[kind][name], expected[kind][name], atol
            for name, (value, ref, atol) in pairs.items():
                try:
                    if first == "on" and second == "off":
                        torch.testing.assert_close(value, ref, atol=0, rtol=0)
                    elif name == "aux":
                        torch.testing.assert_close(value, ref, atol=atol, rtol=0.03)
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
            exercise(opts.root, opts.case, device_rank)
        finally:
            dist.destroy_process_group()
