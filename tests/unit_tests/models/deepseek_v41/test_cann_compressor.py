"""Production CSA2 adapter against an independent effective-BF16 oracle."""

import pytest
import torch

from torchturbo.models.deepseek_v41.npu import select_compressor
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime import get_device_runtime

from .reference_csa2 import assert_cann_matches_torch, csa2_case, torch_csa2


@pytest.mark.parametrize(
    ("lengths", "after_adamw"),
    [((1, 17, 130, 257), False), ((1023, 1, 1026), False), ((12, 13), True)],
)
def test_cann_csa2_matches_effective_bf16_reference(lengths, after_adamw, record_property, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("CSA2 CANN test requires an NPU")
    vendor = pytest.importorskip("cann_ops_transformer")
    config, x, dy, master = csa2_case(5120, lengths, seed=8097, after_adamw=after_adamw)
    vendor_calls = []
    compressor = vendor.compressor

    def observe_vendor(activation, wkv, wgate, *args, **kwargs):
        assert activation.dtype is wkv.dtype is wgate.dtype is torch.bfloat16
        vendor_calls.append(True)
        return compressor(activation, wkv, wgate, *args, **kwargs)

    monkeypatch.setattr(vendor, "compressor", observe_vendor)
    get_or_create_ops(device_runtime=get_device_runtime())
    fused = select_compressor(5120)
    assert fused is not None

    errors = assert_cann_matches_torch(config, x, dy, master, lengths, fused)
    assert len(vendor_calls) == 1
    for name, error in errors.items():
        record_property(f"{name}_relative_l2", error)


def test_updated_unrounded_master_is_a_distinct_diagnostic():
    lengths = (12, 13)
    config, x, _, master = csa2_case(1024, lengths, seed=1806, after_adamw=True)
    _, latent_from_master = torch_csa2(x, *master, lengths, config.rms_norm_eps)
    _, latent_from_runtime = torch_csa2(x, *(p.bfloat16() for p in master), lengths, config.rms_norm_eps)
    assert not torch.equal(latent_from_master, latent_from_runtime)
