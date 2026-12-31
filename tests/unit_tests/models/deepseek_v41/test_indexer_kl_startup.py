"""Exercise the model's one-time Indexer KL dependency gate on two Gloo ranks."""

import sys
from datetime import timedelta
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from torchturbo import EngineConfig
from torchturbo.models.deepseek_v41 import (
    DeepseekV41Config,
    TurboDeepseekV41ForCausalLM,
)
from torchturbo.ops import OpBinding, OpDispatcher, OpRegistry
from torchturbo.ops.plugins import OpPluginSpec
from torchturbo.ops.registry import registry
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.npu import NpuRuntime


def _worker(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "kl-startup").as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=8),
    )
    try:
        for fault, message in (
            ("host", "Host Engram"),
            ("rows", "Host Engram"),
            ("width", "Host Engram"),
            ("pad", "Host Engram"),
            ("short", "compress_ratios"),
            ("layout", "same decoder compress_ratios"),
            ("reindex", "layer 2 requires an Indexer key source"),
            ("kl", "finite"),
            ("flag", "boolean"),
        ):
            text = {
                "engram_layer_ids": [0],
                "engram_num_embeddings": [67 + rank if fault == "rows" else 67],
                "engram_head_dim": 4 + rank if fault == "width" else 4,
            }
            if fault == "reindex":
                text.update(
                    num_hidden_layers=3, compress_ratios=[0, 2, 2],
                    kv_source_layer_ids=[1], index_source_layer_ids=[1 + rank],
                )
            config = DeepseekV41Config(text_config=text)
            if rank and fault == "host":
                config.text_config.engram_layer_ids = config.text_config.engram_num_embeddings = []
            if rank and fault == "pad":
                config.text_config.engram_pad_token_id = 1
            if rank and fault == "short":
                config.text_config.compress_ratios.pop()
            if rank and fault == "layout":
                config.text_config.compress_ratios[0] = 2
            if rank and fault == "kl":
                config.text_config.indexer_kl_loss_coeff = "oops"
            if rank and fault == "flag":
                config.text_config.train_engram = "bad"
            with (
                patch("torchturbo.models.deepseek_v41.model.get_device_runtime", NpuRuntime),
                pytest.raises(ValueError, match=message) as error,
            ):
                with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
                    pytest.fail("Mismatched startup settings were accepted")
            errors = [None, None]
            dist.all_gather_object(errors, (type(error.value).__name__, str(error.value)))
            assert errors[0] == errors[1]

        # Keep attention available even when the KL extension fails to import.
        bindings = [
            OpBinding(name, f"test::{name}", torch.add, (TurboDevice.NPU,))
            for name in ("sparse_flash_mla", "lightning_indexer_v2")
        ]
        OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
        for fault in ("none", "missing", "grad", "import", "config", "disabled", "mixed", "coefficient"):
            config = DeepseekV41Config(text_config={
                "num_hidden_layers": 1, "compress_ratios": [2],
                "kv_source_layer_ids": [0], "index_source_layer_ids": [0],
                "index_head_dim": 128, "index_topk": 512,
                "head_dim": 512, "sliding_window": 128, "num_attention_heads": 2,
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
            local = OpRegistry()
            for spec in registry.list():
                local.register(spec)
            error = None
            with (
                patch.dict(sys.modules, {"cann_ops_transformer": vendor}),
                patch("torchturbo.ops.ops._OPS", OpDispatcher(
                    device_runtime=NpuRuntime(), registry=local, plugin_specs=[OpPluginSpec("test", bindings)],
                )),
                patch("torchturbo.models.deepseek_v41.npu.get_device_runtime",
                      return_value=SimpleNamespace(turbo_device=TurboDevice.NPU)),
            ):
                try:
                    with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()), torch.device("meta"):
                        prepared = TurboDeepseekV41ForCausalLM._from_config(config)
                        prepared.on_parallelized({"sp": {"sp_size": 1, "sp_rank": 0, "sp_group": None}})
                except Exception as exc:
                    error = (type(exc).__name__, str(exc))
            errors = [None, None]
            dist.all_gather_object(errors, error)
            assert errors[0] == errors[1], (fault, errors)
            if fault in ("none", "disabled"):
                assert error is None, (fault, error)
            else:
                expected = {
                    "missing": ("RuntimeError", "op='sli_kl_loss'"),
                    "grad": ("RuntimeError", "op='sli_kl_loss'"),
                    "import": ("RuntimeError", "op='sli_kl_loss'"),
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


def test_sft_kl_config_reaches_dependency_check(config):
    config.text_config.indexer_kl_loss_coeff = 0.03125
    with pytest.raises(ValueError, match="Indexer KL requires the fused sparse attention"):
        with TurboDeepseekV41ForCausalLM.init_context(config, EngineConfig()):
            pytest.fail("AUTO must not silently select native KL on CPU")
    assert config.text_config.indexer_kl_loss_coeff == 0.03125
