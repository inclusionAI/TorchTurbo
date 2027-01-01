"""Packed CSA output and gradients across CPU gloo SP groups."""

from __future__ import annotations

import copy
import itertools
import os
import sys
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.models.ling3_3_flash import csa
from torchturbo.models.ling3_3_flash.csa import csa_forward
from torchturbo.models.ling3_3_flash.model import Ling33FlashMultiLatentAttention
from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime

from .fixtures import make_variant_text_config


def _run_csa_sp(
    rank: int, init_file: str, sp_size: int, variant: str, weighted: bool, train_indexer: bool = False
) -> None:
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=sp_size,
        timeout=timedelta(seconds=120),
    )
    try:
        torch.manual_seed(211 + sp_size + int(weighted) + len(variant))
        config = make_variant_text_config(
            variant,
            index_weighted_pooling=weighted,
            indexer_trainable=train_indexer,
            dsa_indexer_loss_coeff=0.1 if train_indexer else 0.0,
        )
        attention = Ling33FlashMultiLatentAttention(config, layer_idx=0).float()
        parallel = copy.deepcopy(attention)

        global_length = 32
        local_length = global_length // sp_size
        local_slice = slice(rank * local_length, (rank + 1) * local_length)
        global_hidden = torch.randn(1, global_length, config.hidden_size)
        global_hidden.requires_grad_()
        reference_hidden = global_hidden.detach().clone().requires_grad_()
        phases = torch.randn(1, global_length, config.qk_rope_head_dim // 2).repeat(1, 1, 2)
        cos, sin = phases.cos(), phases.sin()
        # Leave the last rank entirely padded during KL training.
        cu_seq_lens = torch.tensor([0, 3, 14, 23 if train_indexer else 25], dtype=torch.int32)
        valid_global = torch.arange(global_length) < int(cu_seq_lens[-1])
        valid_local = valid_global[local_slice]

        csa.ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
        expected, _, _ = attention(
            reference_hidden,
            (cos, sin),
            None,
            None,
            cu_seq_lens_q=cu_seq_lens,
        )
        local_hidden = global_hidden[:, local_slice].detach().clone().requires_grad_()
        with patch.object(
            csa.ops, "generic_block_sparse_attention", wraps=csa.ops.generic_block_sparse_attention,
        ) as gbsa:
            actual, _, _ = csa_forward(
                parallel,
                local_hidden,
                (cos[:, local_slice], sin[:, local_slice]),
                None,
                sp_group=dist.group.WORLD,
                sp_size=sp_size,
                sp_rank=rank,
                cu_seq_lens_q=cu_seq_lens,
            )

        # Derive expected per-sample lengths from the global packing boundaries.
        q_lengths, kv_lengths = [], []
        for start, stop in itertools.pairwise(cu_seq_lens.tolist()):
            left = max(start, local_slice.start)
            right = min(stop, local_slice.stop)
            if left < right:
                q_lengths.append(right - left)
                kv_lengths.append(right - start)
        assert gbsa.call_count == int(bool(q_lengths))
        for call in gbsa.call_args_list:
            q, k, indices, counts, _ = call.args
            assert q.shape[0] == indices.shape[0] == counts.shape[0] == sum(q_lengths)
            assert k.shape[0] == sum(kv_lengths)
            assert call.kwargs["lengths_q"] == tuple(q_lengths)
            assert call.kwargs["lengths_kv"] == tuple(kv_lengths)
        assert torch.count_nonzero(actual[:, ~valid_local]) == 0

        context = (
            f"sp_size={sp_size}, rank={rank}, variant={variant}, weighted={weighted}"
        )
        torch.testing.assert_close(
            actual[:, valid_local],
            expected[:, local_slice][:, valid_local],
            rtol=1e-5,
            atol=1e-6,
            msg=context,
        )
        generator = torch.Generator(device="cpu").manual_seed(7919)
        global_probe = torch.randn(
            1,
            global_length,
            config.hidden_size,
            generator=generator,
            dtype=actual.dtype,
            device=actual.device,
        )
        global_probe[:, ~valid_global] = 0
        probe = global_probe[:, local_slice]
        if train_indexer:
            loss = parallel._last_indexer_kl_loss
            dist.all_reduce(loss)
            assert attention._last_indexer_kl_loss > 0
            torch.testing.assert_close(loss / sp_size, attention._last_indexer_kl_loss)
        actual.backward(probe)
        expected.backward(global_probe)
        reference_input_grad = reference_hidden.grad[:, local_slice]

        for (name, parameter), (_, reference_parameter) in zip(
            parallel.named_parameters(),
            attention.named_parameters(),
            strict=True,
        ):
            if name.startswith("indexer.") and not train_indexer:
                assert parameter.grad is None
                continue
            assert parameter.grad is not None, (context, name)
            dist.all_reduce(parameter.grad, group=dist.group.WORLD)
            if name.startswith("indexer."):
                parameter.grad.div_(sp_size)
            parameter_diff_tensor = parameter.grad - reference_parameter.grad
            reference_norm = reference_parameter.grad.norm().item()
            relative_diff = parameter_diff_tensor.norm().item() / (
                reference_norm + 1e-12
            )
            assert relative_diff <= 1e-5, (context, name, relative_diff)
            # float32 all-reduce over 8/16 shards reorders the summation of
            # near-zero gradient elements, so the per-element floor stays at
            # 1e-5 while the norm-relative check above remains at 1e-5.
            torch.testing.assert_close(
                parameter.grad,
                reference_parameter.grad,
                rtol=1e-5,
                atol=1e-5,
                msg=f"{context}, parameter={name}",
            )

        torch.testing.assert_close(
            local_hidden.grad,
            reference_input_grad,
            rtol=1e-5,
            atol=1e-6,
            msg=context,
        )
    finally:
        dist.destroy_process_group()


pytestmark = pytest.mark.skipif(os.getenv("TT_TEST_CSA_DISTRIBUTED") != "1", reason="multi-process Gloo test")


@pytest.mark.parametrize(
    "sp_size,variant,weighted",
    [
        (2, "base", False),
        (2, "layernorm_index", True),
        (4, "q_lora", False),
        (4, "non_interleave", True),
        (8, "head_wise_gate", False),
        (8, "base", True),
        (16, "realistic", False),
        (16, "realistic", True),
    ],
)
def test_csa_sp_matches_eager_outputs_and_gradients(tmp_path, sp_size, variant, weighted):
    mp.spawn(
        _run_csa_sp,
        args=(str(tmp_path / "csa-sp"), sp_size, variant, weighted),
        nprocs=sp_size,
        join=True,
    )


def test_trainable_indexer_with_padding_only_rank(tmp_path):
    mp.spawn(
        _run_csa_sp,
        args=(str(tmp_path / "csa-kl"), 4, "realistic", True, True),
        nprocs=4,
        join=True,
    )
