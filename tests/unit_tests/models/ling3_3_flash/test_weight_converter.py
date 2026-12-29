import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from torchturbo.engine.backends.fsdp2.checkpoint.weight_saver import ShardedParamManager
from torchturbo.models.ling3_3_flash.model import (
    TurboLing33FlashForConditionalGeneration,
)

from .fixtures import make_variant_vlm_config


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
def test_checkpoint_round_trip(tmp_path, monkeypatch, weighted, norm):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    context = {"ep": {"ep_group": None, "ep_rank": 0, "ep_size": 1}}
    config = make_variant_vlm_config(
        hybrid=True, index_weighted_pooling=weighted, index_k_norm_type=norm,
    )
    model = TurboLing33FlashForConditionalGeneration(config)
    prefix = "model.layers.1.attention."
    tensors = {
        name: torch.randn_like(param)
        for name, param in model.named_parameters()
        if name.startswith(prefix + "indexer.") or name in {prefix + "w_kc", prefix + "w_vc"}
    }
    assert {prefix + "w_kc", prefix + "w_vc", prefix + "indexer.wk.weight"} <= tensors.keys()
    filename = "model.safetensors"
    save_file(tensors, tmp_path / filename)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, filename)}))
    converter = model.get_weight_converter(context, str(tmp_path))
    assert converter.config is config.text_config
    model.load_state_dict(load_file(tmp_path / filename), strict=False)
    for name, param in tensors.items():
        sizes = {name: param.numel() * param.element_size()}
        assert not converter.is_virtual_key(name)
        assert converter.get_param_load_entries(name, param.numel()) == ([name], None, sizes)
        assert converter.get_param_save_entries(name, param.numel()) == ([name], [], sizes)

    manager = object.__new__(ShardedParamManager)
    manager.move_to_cpu = True
    manager.rank = 0
    manager.model = model
    manager.param_converter = converter
    manager._get_cpu_memory_usage_percent = lambda: 0
    manager._get_gpu_memory_usage_percent = lambda: 0
    manager._lora_delta_map = {}
    saved = manager._get_local_hf_state_dict(set(tensors))
    output = tmp_path / "output.safetensors"
    save_file(saved, output)
    torch.testing.assert_close(load_file(output), tensors, rtol=0, atol=0)
