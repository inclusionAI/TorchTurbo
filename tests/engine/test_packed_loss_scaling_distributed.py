"""Distributed CPU verification for packed RL loss scaling across DP and Ulysses SP."""

from __future__ import annotations

import os
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from torchturbo.adapters.rl.sp import sp_gather_and_unpad
from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import TorchTurboEngine

_HAS_GLOO = dist.is_available() and dist.is_gloo_available()


class _ToySPLM(nn.Module):
    """Minimal sequence-parallel LM whose forward runs on the local SP slice."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **_kwargs) -> SimpleNamespace:
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return SimpleNamespace(logits=self.head(h))


def _build_packed_mb(
    sample_specs: list[tuple[int, int, float]],
    vocab_size: int,
    sp_size: int,
    sp_rank: int,
    generator: torch.Generator,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build a packed micro-batch with SP slicing matching TorchTurbo's RL contract."""

    input_ids_parts = []
    mask_parts = []
    adv_parts = []
    cu = [0]
    shifted_cu = [0]
    for prompt_len, resp_len, adv in sample_specs:
        seq_len = prompt_len + resp_len
        ids = torch.randint(0, vocab_size, (seq_len,), generator=generator, dtype=torch.long)
        input_ids_parts.append(ids)
        mask = torch.zeros(seq_len - 1, dtype=torch.float32)
        mask[seq_len - 1 - resp_len :] = 1.0
        mask_parts.append(mask)
        adv_parts.append(torch.full((seq_len - 1,), float(adv), dtype=torch.float32))
        cu.append(cu[-1] + seq_len)
        shifted_cu.append(shifted_cu[-1] + seq_len - 1)

    full_ids = torch.cat(input_ids_parts, dim=0)
    total_len = int(full_ids.numel())
    sp_pad = (-total_len) % sp_size
    padded_ids = (
        torch.cat([full_ids, torch.zeros(sp_pad, dtype=torch.long)], dim=0)
        if sp_pad > 0
        else full_ids
    )
    rolled_full = torch.roll(padded_ids, shifts=-1, dims=0)

    chunk_len = int(padded_ids.numel()) // sp_size
    local_ids = padded_ids[sp_rank * chunk_len : (sp_rank + 1) * chunk_len]
    local_rolled = rolled_full[sp_rank * chunk_len : (sp_rank + 1) * chunk_len]

    orig_mb = {
        "input_ids": full_ids,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "shifted_cu_seqlens": torch.tensor(shifted_cu, dtype=torch.int32),
        "ppo_loss_mask": torch.cat(mask_parts, dim=0),
        "advantages": torch.cat(adv_parts, dim=0),
        "num_samples": len(sample_specs),
    }
    padded_mb = {
        "input_ids": local_ids.unsqueeze(0),
        "_pad_length": 0,
        "_sp_pad_size": sp_pad,
        "_input_ids_rolled": local_rolled,
    }
    return {"orig_mb": orig_mb, "padded_mb": padded_mb}


def _reference_gradients(
    base_state: dict[str, torch.Tensor],
    vocab_size: int,
    hidden_size: int,
    all_dp_mbs: list[list[dict[str, dict[str, torch.Tensor]]]],
    mode: str,
) -> tuple[list[torch.Tensor], float]:
    """Compute exact single-process ground-truth gradients and grad_norm."""

    ref_model = _ToySPLM(vocab_size, hidden_size)
    ref_model.load_state_dict(base_state)

    sample_losses = []
    total_tok_loss = torch.tensor(0.0)
    total_toks = torch.tensor(0.0)
    for dp_mbs in all_dp_mbs:
        for mb_item in dp_mbs:
            orig = mb_item["orig_mb"]
            logits = ref_model(orig["input_ids"].unsqueeze(0)).logits.squeeze(0)
            cu = orig["cu_seqlens"]
            shifted_cu = orig["shifted_cu_seqlens"]
            mask = orig["ppo_loss_mask"]
            adv = orig["advantages"]

            lp_parts = []
            for i in range(len(cu) - 1):
                s, e = int(cu[i].item()), int(cu[i + 1].item())
                logp = torch.log_softmax(logits[s : e - 1], dim=-1)
                lp_parts.append(
                    logp.gather(-1, orig["input_ids"][s + 1 : e].unsqueeze(-1)).squeeze(-1)
                )
            lp = torch.cat(lp_parts, dim=0)
            per_tok = -adv * lp
            total_tok_loss = total_tok_loss + (per_tok * mask).sum()
            total_toks = total_toks + mask.sum()
            for i in range(len(shifted_cu) - 1):
                s, e = int(shifted_cu[i].item()), int(shifted_cu[i + 1].item())
                m = mask[s:e]
                if m.sum() > 0:
                    sample_losses.append((per_tok[s:e] * m).sum() / m.sum())

    ref_loss = (
        torch.stack(sample_losses).mean()
        if mode == "sample"
        else total_tok_loss / total_toks
    )
    ref_loss.backward()
    grads = [p.grad.detach().clone() for p in ref_model.parameters()]
    grad_norm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads])).item()
    return grads, grad_norm


def _distributed_worker(
    rank: int,
    dp_size: int,
    sp_size: int,
    mode: str,
    legacy_sp_weight_scale: bool,
    use_raw_logits_process_fn: bool,
    init_file: str,
) -> None:
    world_size = dp_size * sp_size
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo"
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        # Match FSDP2Backend layout: consecutive ranks share an SP group;
        # matching SP ranks across groups share a DP group.
        sp_groups = [
            dist.new_group(list(range(d * sp_size, (d + 1) * sp_size)))
            for d in range(dp_size)
        ]
        dp_groups = [
            dist.new_group([d * sp_size + s for d in range(dp_size)])
            for s in range(sp_size)
        ]
        dp_rank = rank // sp_size
        sp_rank = rank % sp_size
        sp_group = sp_groups[dp_rank]
        dp_group = dp_groups[sp_rank]

        vocab_size = 13
        hidden_size = 8
        torch.manual_seed(123)
        base_model = _ToySPLM(vocab_size, hidden_size)
        base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

        # Asymmetric DP workload:
        #   DP rank 0: 1 micro-batch with 1 short sample (resp_len=10)
        #   DP rank 1: 2 micro-batches with 3 samples (resp_lens=30, 80, 120)
        # Global: 4 samples, 240 valid tokens -> L_bar = 60.0.
        dp_specs = [
            [[(3, 10, 1.3)]],
            [[(4, 30, -0.8), (3, 80, 0.6)], [(5, 120, -1.1)]],
        ]
        all_dp_mbs = []
        for dp_idx, mb_specs_list in enumerate(dp_specs):
            dp_mbs = []
            for mb_idx, specs in enumerate(mb_specs_list):
                gen = torch.Generator().manual_seed(1000 + dp_idx * 100 + mb_idx)
                dp_mbs.append(
                    _build_packed_mb(specs, vocab_size, sp_size, sp_rank, gen)
                )
            all_dp_mbs.append(dp_mbs)

        ref_grads, ref_norm = _reference_gradients(
            base_state, vocab_size, hidden_size, all_dp_mbs, mode
        )

        engine = object.__new__(TorchTurboEngine)
        engine.config = EngineConfig()
        engine.model = _ToySPLM(vocab_size, hidden_size)
        engine.model.load_state_dict(base_state)
        engine.get_sp_info = lambda: {
            "sp_size": sp_size,
            "sp_rank": sp_rank,
            "sp_group": sp_group,
        }
        engine.get_dp_info = lambda: {
            "dp_size": dp_size,
            "dp_rank": dp_rank,
            "dp_group": dp_group,
        }

        def loss_fn(logprobs, entropy, mb_input):
            del entropy
            mask = mb_input["ppo_loss_mask"]
            adv = mb_input["advantages"]
            per_tok = -adv * logprobs
            if mode == "token":
                return (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
            cu = mb_input["shifted_cu_seqlens"]
            sample_losses = []
            for i in range(len(cu) - 1):
                s, e = int(cu[i].item()), int(cu[i + 1].item())
                m = mask[s:e]
                if m.sum() > 0:
                    sample_losses.append((per_tok[s:e] * m).sum() / m.sum())
            return torch.stack(sample_losses).mean()

        def loss_weight_fn(mb_input):
            if mode == "token":
                w = mb_input["ppo_loss_mask"].float().sum()
            else:
                w = torch.tensor(float(mb_input["num_samples"]), dtype=torch.float32)
            if legacy_sp_weight_scale and sp_size > 1:
                w = w * sp_size
            return w

        process_fn = None
        if use_raw_logits_process_fn:

            def process_fn(logits, ctx, inner_loss_fn):
                gathered_logits = sp_gather_and_unpad(
                    logits,
                    gather_dim=0,
                    unpad_dim=0,
                    padding_size=int(ctx["sp_pad_size"]),
                    sp_group=sp_group,
                    grad_scaler=True,
                )
                mb = ctx["mb_input"]
                cu = mb["cu_seqlens"]
                lp_parts = []
                for i in range(len(cu) - 1):
                    s, e = int(cu[i].item()), int(cu[i + 1].item())
                    logp = torch.log_softmax(gathered_logits[s : e - 1], dim=-1)
                    lp_parts.append(
                        logp.gather(-1, mb["input_ids"][s + 1 : e].unsqueeze(-1)).squeeze(-1)
                    )
                lp = torch.cat(lp_parts, dim=0)
                return inner_loss_fn(logprobs=lp, entropy=None, mb_input=mb)

        engine.forward_backward_batch(
            all_dp_mbs[dp_rank],
            process_fn=process_fn,
            loss_fn=loss_fn,
            loss_weight_fn=loss_weight_fn,
        )

        # Simulate FSDP2 post_backward ReduceOp.AVG over the full world_size = DP * SP.
        actual_grads = []
        for p in engine.model.parameters():
            g = p.grad.detach().clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g /= float(world_size)
            actual_grads.append(g)

        actual_norm = torch.linalg.vector_norm(
            torch.cat([g.reshape(-1) for g in actual_grads])
        ).item()

        assert actual_norm == pytest.approx(ref_norm, rel=1e-5), (
            f"rank={rank} mode={mode} legacy_sp={legacy_sp_weight_scale} "
            f"raw_logits={use_raw_logits_process_fn}: "
            f"grad_norm actual={actual_norm:.8f} vs ref={ref_norm:.8f} "
            f"(ratio={actual_norm / ref_norm:.6f})"
        )
        for actual_g, ref_g in zip(actual_grads, ref_grads, strict=True):
            assert torch.allclose(actual_g, ref_g, atol=1e-5, rtol=1e-5), (
                f"rank={rank} max_diff={(actual_g - ref_g).abs().max().item()}"
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not _HAS_GLOO,
    reason="requires torch.distributed with Gloo support",
)
@pytest.mark.parametrize(
    ("mode", "legacy_sp_weight_scale", "use_raw_logits_process_fn"),
    [
        ("sample", False, False),
        ("sample", True, False),
        ("token", False, False),
        ("token", True, False),
        ("sample", False, True),
    ],
    ids=[
        "sample-clean-weight",
        "sample-legacy-sp-scaled-weight",
        "token-clean-weight",
        "token-legacy-sp-scaled-weight",
        "sample-raw-logits-process-fn",
    ],
)
def test_distributed_dp_sp_packed_loss_scaling_matches_reference(
    tmp_path,
    mode: str,
    legacy_sp_weight_scale: bool,
    use_raw_logits_process_fn: bool,
) -> None:
    dp_size = 2
    sp_size = 2
    init_file = str(tmp_path / f"dist_{mode}_{legacy_sp_weight_scale}_{use_raw_logits_process_fn}")
    mp.spawn(
        _distributed_worker,
        args=(
            dp_size,
            sp_size,
            mode,
            legacy_sp_weight_scale,
            use_raw_logits_process_fn,
            init_file,
        ),
        nprocs=dp_size * sp_size,
        join=True,
    )
