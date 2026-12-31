"""Packed attention outputs and gradients across real Ulysses collectives."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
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

from torchturbo.adapters.rl import (
    build_packed_mtp_targets,
    compute_ce_loss_sp,
    count_packed_mtp_valid_tokens,
)
from torchturbo.models.modules.attention.qk_clip import QKClipState
from torchturbo.models.modules.attention.ulysses import (
    patch_forward_for_sp_input_slicing,
    ulysses_pad_inputs,
)
from torchturbo.models.modules.attention.ulysses.ulysses import (
    ulysses_flash_attention_forward,
)
from torchturbo.models.modules.lm_head import LMHead
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

from .bailing_hybrid.fixtures import hybrid_config
from .flash_attention_fakes import lazy_flash_attention_kernels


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
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM

    torch.manual_seed(42)
    model = TurboBailingMoeV3ForCausalLM(hybrid_config(2)).train()
    model.lm_head.__class__ = LMHead
    model._mtp_detach_heads = model.model._mtp_detach_heads = True

    # The first sample has no draft targets. Only the first head has a
    # target on rank 1, but both ranks must participate in both reductions.
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8]])
    samples = [model(input_ids=sample).mtp_logits for sample in ids.split([2, 5], dim=1)]
    reference = [torch.cat(pair, dim=1) for pair in zip(*samples, strict=True)]
    labels = torch.tensor([
        [-100, -100, 6, 7, 8, -100, -100],
        [-100, -100, 7, 8, -100, -100, -100],
    ])
    expected_loss = F.cross_entropy(
        torch.stack(reference).flatten(0, 2), labels.flatten(), reduction="sum"
    )
    expected_loss.backward()
    assert model.lm_head.weight.grad is None
    assert model.model.word_embeddings.weight.grad is None
    assert model.model.norm.weight.grad is None
    for layer in model.model.layers[-2:]:
        assert layer.eh_proj.weight.grad.norm() > 0
    expected_grads = {name: p.grad for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    model.model._use_flash_attention_2 = True
    sp_info = dict(sp_group=dist.group.WORLD, sp_size=2, sp_rank=rank)
    model.register_sp_attention_interface(sp_info)
    spec = model.get_sequence_parallel_input_slicing_spec()
    patch_forward_for_sp_input_slicing(spec, **sp_info)
    cu = torch.tensor([0, 2, 7], dtype=torch.int32)
    inputs = ulysses_pad_inputs(dict(
        input_ids=ids, position_ids=torch.tensor([[0, 1, 0, 1, 2, 3, 4]]),
        cache_position=torch.arange(ids.size(1)),
        cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=5, max_length_k=5,
    ), spec, 2)
    embedded = []
    with model.model.word_embeddings.register_forward_pre_hook(
        lambda module, args: embedded.append(args[0])
    ):
        actual = model(**inputs).mtp_logits
    shard = slice(rank * 4, (rank + 1) * 4)
    expected_ids = torch.tensor([
        [2, 3, 4, 5, 6, 7, 8, 0],
        [3, 0, 5, 6, 7, 8, 0, 0],
        [0, 0, 6, 7, 8, 0, 0, 0],
    ])
    torch.testing.assert_close(torch.cat(embedded), expected_ids[:, shard])

    # Direct decoder calls must see the same next token across the rank boundary.
    positions = []
    with torch.no_grad(), model.model.rotary_emb.register_forward_pre_hook(
        lambda _, args: positions.append(args[1])
    ):
        inferred = dict(inputs, position_ids=None, cache_position=None)
        direct = model.model(**inferred)
        explicit_none = model(**inferred, mtp_shifted_input_ids=None)
        embedded_inputs = dict(inputs, mtp_shifted_input_ids=expected_ids[1:].split(1))
        embedded_inputs["inputs_embeds"] = model.model.word_embeddings(embedded_inputs.pop("input_ids"))
        precomputed = model.model(**embedded_inputs)
        for hidden, logits in zip(direct.mtp_hidden_states, actual, strict=True):
            torch.testing.assert_close(model.lm_head(hidden), logits)
    for local_positions in positions:
        torch.testing.assert_close(local_positions, inputs["position_ids"][:, shard])
    torch.testing.assert_close(explicit_none.mtp_logits, actual)
    torch.testing.assert_close(direct.mtp_hidden_states, precomputed.mtp_hidden_states)

    mask = torch.ones(5)
    counts = count_packed_mtp_valid_tokens(mask, cu, len(actual))
    losses = []
    for head, (logits, expected) in enumerate(zip(actual, reference, strict=True)):
        valid = expected[:, shard]
        torch.testing.assert_close(logits[:, :valid.size(1)], valid)
        targets, _ = build_packed_mtp_targets(ids[0], mask, cu, head)
        torch.testing.assert_close(targets, labels[head])
        loss, count = compute_ce_loss_sp(logits, targets[None], sp_pad_size=1, **sp_info)
        assert count == counts[head] == labels[head].ne(-100).sum()
        losses.append(loss)
    total = sum(losses)
    torch.testing.assert_close(total, expected_loss)
    total.backward()
    for name, param in model.named_parameters():
        if expected_grads[name] is None:
            assert param.grad is None
            continue
        # Match FSDP averaging after the differentiable SP sum.
        dist.all_reduce(param.grad)
        param.grad.div_(dist.get_world_size())
        torch.testing.assert_close(param.grad, expected_grads[name], atol=1e-5, rtol=1e-4)


def _check_attention_cases(rank: int) -> None:
    # Cover an entirely padded rank, a sequence crossing ranks, and no padding.
    for num_valid_tokens, is_causal, collect_maxima in product(
        (3, 7, 8), (False, True), (False, True),
    ):
        _check_packed_attention(rank, num_valid_tokens, is_causal, collect_maxima)


def _run_packed_attention(rank: int, init_file: str, check: Callable[[int], None]) -> None:
    torch.set_num_threads(1)
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo",
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        get_or_create_ops(device_runtime=CpuRuntime())
        flash_kernels = lazy_flash_attention_kernels(None, _cpu_varlen_attention)
        # Let Transformers build its own version-specific kwargs processors.
        with patch.object(flash_utils, "_lazy_imports", return_value=flash_kernels):
            flash_utils.lazy_import_flash_attention("flash_attention_2")
            check(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()),
    reason="requires torch.distributed with Gloo support",
)
@pytest.mark.parametrize(
    "check", [_check_attention_cases, _check_hybrid_mtp], ids=["attention", "hybrid_mtp"]
)
def test_packed_ulysses_matches_independent_samples_across_ranks(tmp_path, check) -> None:
    mp.spawn(
        _run_packed_attention,
        args=(str(tmp_path / "packed-attention"), check),
        nprocs=2,
        join=True,
    )
