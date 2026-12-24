"""Exercise the model's one-time Indexer KL dependency gate on two Gloo ranks."""

from datetime import timedelta
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import sys

import pytest
import torch
import torch.distributed as dist

from torchturbo import EngineConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.ops import OpDispatcher
from torchturbo.ops.registry import registry
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.npu import NpuRuntime


def _worker(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "kl-startup").as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=8),
    )
    try:
        for fault in ("none", "missing", "grad", "import", "config", "disabled", "mixed", "coefficient"):
            config = DeepseekV41Config(text_config={
                "num_hidden_layers": 1, "compress_ratios": [2],
                "kv_source_layer_ids": [0], "index_source_layer_ids": [0],
                "index_head_dim": 128, "index_topk": 512,
                "indexer_kl_loss_coeff": 0 if fault == "disabled" else 0.001,
            })
            vendor = ModuleType("cann_ops_transformer")
            if fault != "grad" or rank != 1:
                vendor.sparse_lightning_indexer_kl_loss_grad = lambda: None
            if fault != "missing" or rank != 1:
                vendor.sparse_lightning_indexer_kl_loss_grad_metadata = lambda: None
            if (fault == "import" and rank == 1) or fault == "disabled":
                vendor = None
            if fault == "config" and rank == 1:
                config.text_config.index_topk = 3
            if fault == "mixed" and rank == 1:
                config.text_config.indexer_kl_loss_coeff = 0
            if fault == "coefficient" and rank == 1:
                config.text_config.indexer_kl_loss_coeff = False
            error = None
            with (
                patch.dict(sys.modules, {"cann_ops_transformer": vendor}),
                patch("torchturbo.ops.ops._OPS", OpDispatcher(device_runtime=NpuRuntime(), registry=registry)),
                patch("torchturbo.models.deepseek_v41.model.get_device_runtime",
                      return_value=SimpleNamespace(turbo_device=TurboDevice.NPU)),
                patch("torchturbo.models.deepseek_v41.npu.resolve_fused_ops",
                      return_value=SimpleNamespace(enabled=("sparse_attention", "lightning_indexer"))),
            ):
                try:
                    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
                        pass
                except Exception as exc:
                    error = (type(exc).__name__, str(exc))
            errors = [None, None]
            dist.all_gather_object(errors, error)
            assert errors[0] == errors[1], (fault, errors)
            if fault in ("none", "disabled"):
                assert error is None, (fault, error)
            else:
                expected = {
                    "missing": ("RuntimeError", "npu_sli_kl_loss_grad_metadata"),
                    "grad": ("RuntimeError", "op='sli_kl_loss'"),
                    "import": ("RuntimeError", "npu_sli_kl_loss_grad_metadata"),
                    "config": ("ValueError", "index_head_dim=128"),
                    "mixed": ("ValueError", "same indexer_kl_loss_coeff"),
                    "coefficient": ("ValueError", "must be finite and non-negative"),
                }[fault]
                assert error is not None and error[0] == expected[0] and expected[1] in error[1], (fault, errors)
    finally:
        dist.destroy_process_group()


def test_indexer_kl_dependencies_fail_together(tmp_path, monkeypatch):
    if not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, (tmp_path,), nprocs=2)


def test_sft_kl_override_reaches_dependency_check(config, monkeypatch):
    monkeypatch.setenv("DSV41_INDEXER_KL_LOSS_COEFF", "0.03125")
    with pytest.raises(ValueError, match="Indexer KL requires the fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("Native does not support Indexer KL")
    assert config.text_config.indexer_kl_loss_coeff == 0.03125
