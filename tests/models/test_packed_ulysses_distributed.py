"""Packed attention outputs and gradients across real Ulysses collectives."""

from __future__ import annotations

import os
import sys
from datetime import timedelta
from itertools import product
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import transformers.modeling_flash_attention_utils as flash_utils
from torch import Tensor

from torchturbo.adapters.rl import packed
from torchturbo.models.modules.attention import interface
from torchturbo.models.modules.attention.qk_clip import QKClipState
from torchturbo.models.modules.attention.ulysses.ulysses import (
    ulysses_flash_attention_forward,
)
from torchturbo.ops import OpDispatcher, registry
from torchturbo.runtime.cpu import CpuRuntime

from .flash_attention_fakes import lazy_flash_attention_kernels, process_flash_kwargs


def _cpu_varlen_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    causal: bool,
    softmax_scale: float,
    **kwargs,
) -> Tensor:
    # Only replace the unavailable FlashAttention kernel; HF dispatch stays real.
    assert query.shape[0] == int(cu_seqlens_q[-1])
    assert key.shape[0] == value.shape[0] == int(cu_seqlens_k[-1])
    outputs = []
    for q_start, q_end, k_start, k_end in zip(
        cu_seqlens_q[:-1], cu_seqlens_q[1:],
        cu_seqlens_k[:-1], cu_seqlens_k[1:],
        strict=True,
    ):
        output = F.scaled_dot_product_attention(
            query[q_start:q_end].transpose(0, 1),
            key[k_start:k_end].transpose(0, 1),
            value[k_start:k_end].transpose(0, 1),
            is_causal=causal,
            scale=softmax_scale,
        )
        outputs.append(output.transpose(0, 1))
    return torch.cat(outputs)


def _reference_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    lengths: tuple[int, ...],
    is_causal: bool,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Evaluate samples independently, without production packing utilities."""
    outputs, maxima = [], []
    start = 0
    for length in lengths:
        q, k, v = (
            tensor[:, start:start + length].transpose(1, 2)
            for tensor in (query, key, value)
        )
        outputs.append(F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale,
        ).transpose(1, 2))
        scores = (q.detach() @ k.detach().transpose(-1, -2)) * scale
        if is_causal:
            future = torch.ones(length, length, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future, -torch.inf)
        maxima.append(scores.amax(dim=(0, 2, 3)))
        start += length
    output = torch.cat(outputs, dim=1)
    output = F.pad(output, (0, 0, 0, 0, 0, query.shape[1] - start))
    return output, torch.stack(maxima).amax(dim=0)


def _check_packed_attention(
    rank: int, num_valid_tokens: int, is_causal: bool, collect_maxima: bool,
) -> None:
    torch.manual_seed(num_valid_tokens)
    query, key, value = (torch.randn(1, 8, 4, dim) for dim in (2, 2, 3))
    for tensor in (query, key, value):
        # A leaked tail would dominate both attention and maximum-logit statistics.
        tensor[:, num_valid_tokens:] = 1000.0
        tensor.requires_grad_()
    lengths = (2, num_valid_tokens - 2)
    expected, expected_maxima = _reference_attention(
        query, key, value, lengths, is_causal, scale=0.7,
    )
    output_gradient = torch.randn_like(expected)
    expected_gradients = torch.autograd.grad(
        expected, (query, key, value), output_gradient,
    )

    local_slice = slice(rank * 4, (rank + 1) * 4)
    local_inputs = [
        tensor[:, local_slice].detach().clone().requires_grad_()
        for tensor in (query, key, value)
    ]
    state = QKClipState(torch.full((4,), -torch.inf)) if collect_maxima else None
    cu_seqlens = torch.tensor([0, 2, num_valid_tokens], dtype=torch.int32)
    actual = ulysses_flash_attention_forward(
        *local_inputs,
        None,
        4,
        is_causal,
        position_ids=torch.arange(4).unsqueeze(0),
        sp_group=dist.group.WORLD,
        sp_size=2,
        qk_clip_state=state,
        softmax_scale=0.7,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
    )
    context = (
        f"rank={rank}, valid={num_valid_tokens}, "
        f"causal={is_causal}, maxima={collect_maxima}"
    )

    def failure_message(message: str) -> str:
        return f"{context}\n{message}"

    torch.testing.assert_close(
        actual, expected[:, local_slice], msg=failure_message,
    )
    actual.backward(output_gradient[:, local_slice])
    for local, expected_gradient in zip(local_inputs, expected_gradients, strict=True):
        torch.testing.assert_close(
            local.grad, expected_gradient[:, local_slice], msg=failure_message,
        )
    if state is not None:
        assert state.observed
        local_maxima = torch.full((4,), -torch.inf)
        head_slice = slice(rank * 2, (rank + 1) * 2)
        local_maxima[head_slice] = expected_maxima[head_slice]
        torch.testing.assert_close(state.max_logits, local_maxima, msg=failure_message)
        dist.all_reduce(state.max_logits, op=dist.ReduceOp.MAX)
        torch.testing.assert_close(state.max_logits, expected_maxima, msg=failure_message)


def _check_hybrid_mtp(rank: int) -> None:
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM
    from torchturbo.models.modules.attention.ulysses import (
        patch_forward_for_sp_input_slicing,
        ulysses_pad_inputs,
    )

    torch.manual_seed(42)
    config = BailingMoeV3Config(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4,
        qk_nope_head_dim=2, qk_rope_head_dim=2, kv_lora_rank=4, v_head_dim=4,
        num_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1,
        moe_intermediate_size=8, moe_shared_expert_intermediate_size=8,
        pad_token_id=0, eos_token_id=1, layer_group_size=1, use_cache=False,
        num_nextn_predict_layers=2,
        attn_implementation="eager",
    )
    # Keep native RMSNorm for the CPU reference and distributed model.
    del config.mtp_detach_from_backbone
    with patch.object(TurboBailingMoeV3ForCausalLM, "_pre_init_patches"):
        model = TurboBailingMoeV3ForCausalLM(config).train()

    assert not model.should_detach_mtp_head()
    model.config.mtp_detach_from_backbone = True
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8]])
    samples = [model(input_ids=sample) for sample in ids.split([2, 5], dim=1)]
    reference = [torch.cat(pair, dim=1) for pair in zip(*(o.mtp_logits for o in samples))]
    labels = torch.tensor([
        [[-100, -100, 6, 7, 8, -100, -100]],
        [[-100, -100, 7, 8, -100, -100, -100]],
    ])
    expected_loss = F.cross_entropy(
        torch.stack(reference).flatten(0, 2), labels.flatten(), reduction="sum"
    )
    expected_loss.backward()
    expected_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    model.model._use_flash_attention_2 = True
    model.register_sp_attention_interface({"sp_group": dist.group.WORLD, "sp_size": 2})
    spec = model.get_sequence_parallel_input_slicing_spec()
    patch_forward_for_sp_input_slicing(spec, dist.group.WORLD, 2, rank)
    cu = torch.tensor([0, 2, 7], dtype=torch.int32)
    inputs = ulysses_pad_inputs(dict(
        input_ids=ids, position_ids=torch.tensor([[0, 1, 0, 1, 2, 3, 4]]),
        cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=5, max_length_k=5,
    ), spec, 2)
    embedded = []
    model.model.word_embeddings.register_forward_pre_hook(
        lambda module, args: embedded.append(args[0])
    )
    actual = model(**inputs).mtp_logits
    shard = slice(rank * 4, rank * 4 + 4)
    expected_ids = torch.tensor([
        [2, 3, 4, 5, 6, 7, 8, 0],
        [3, 0, 5, 6, 7, 8, 0, 0],
        [0, 0, 6, 7, 8, 0, 0, 0],
    ])
    torch.testing.assert_close(torch.cat(embedded), expected_ids[:, shard])
    for logits, expected in zip(actual, reference, strict=True):
        valid = expected[:, shard]
        torch.testing.assert_close(logits[:, :valid.size(1)], valid)
    losses = []
    for logits, targets in zip(actual, labels, strict=True):
        loss, count = packed.compute_ce_loss_sp(
            logits, targets, sp_size=2, sp_group=dist.group.WORLD, sp_rank=rank, sp_pad_size=1
        )
        assert count == targets.ne(-100).sum()
        losses.append(loss)
    total = sum(losses)
    torch.testing.assert_close(total, expected_loss)
    total.backward()
    for name, param in model.named_parameters():
        if name in expected_grads:
            # Match FSDP averaging after the differentiable SP sum.
            dist.all_reduce(param.grad)
            param.grad.div_(dist.get_world_size())
            torch.testing.assert_close(param.grad, expected_grads[name], atol=1e-5, rtol=1e-4)
        else:
            assert param.grad is None


def _check_attention_cases(rank: int) -> None:
    # Cover an entirely padded rank, a sequence crossing ranks, and no padding.
    for num_valid_tokens, is_causal, collect_maxima in product(
        (3, 7, 8), (False, True), (False, True),
    ):
        _check_packed_attention(rank, num_valid_tokens, is_causal, collect_maxima)


def _run_packed_attention(rank: int, init_file: str, check) -> None:
    torch.set_num_threads(1)
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo",
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        cpu_ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
        flash_kernels = lazy_flash_attention_kernels(None, _cpu_varlen_attention)
        with (
            patch.object(interface, "ops", cpu_ops),
            patch.object(packed, "ops", cpu_ops),
            patch.object(
                flash_utils, "lazy_import_flash_attention",
                return_value=(flash_kernels, process_flash_kwargs),
            ),
        ):
            check(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()),
    reason="requires torch.distributed with Gloo support",
)
@pytest.mark.parametrize("check", [_check_attention_cases, _check_hybrid_mtp], ids=["attention", "hybrid_mtp"])
def test_packed_ulysses_matches_independent_samples_across_ranks(tmp_path, check) -> None:
    mp.spawn(
        _run_packed_attention,
        args=(str(tmp_path / "packed-attention"), check),
        nprocs=2,
        join=True,
    )
