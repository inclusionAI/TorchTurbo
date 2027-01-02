"""Chunked-loss model contract tests for the FSDP2 backend."""

from __future__ import annotations

import copy
import importlib
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from torchturbo.adapters.msswift.inputs_bridging import bridge_swift_inputs
from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import LossChunkConfig
from torchturbo.models.base import TurboModel
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture(autouse=True)
def _process_ops(monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    yield


def _backend(*, enabled=True, mtp=False, scaling=0.2):
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.rank = 0
    backend.config = SimpleNamespace(
        loss_chunk=LossChunkConfig(enabled=enabled),
        mtp=SimpleNamespace(
            enabled=mtp,
            detach_heads=False,
            loss_scaling_factor=scaling,
            log_loss=False,
        ),
    )
    backend.get_sp_info = lambda: {
        "sp_size": 1,
        "sp_group": None,
        "sp_rank": 0,
    }
    return backend


def _batch():
    input_ids = torch.tensor([[1, 2, 3, 4]])
    return {"input_ids": input_ids, "labels": input_ids.clone()}


class _CountingLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def forward(self, hidden_states):
        self.calls += 1
        return super().forward(hidden_states)


@dataclass
class _ContractOutput(ModelOutput):
    logits: torch.Tensor | None = None
    mtp_logits: list[torch.Tensor] | None = None


class _ContractModel(TurboModel, nn.Module):
    def __init__(
        self,
        *,
        fail_forward=False,
        mtp=False,
        upcast_logits=False,
        dtype=torch.float32,
    ):
        super().__init__()
        torch.manual_seed(3)
        self.hidden = nn.Parameter(torch.randn(1, 4, 3, dtype=dtype))
        self.lm_head = _CountingLinear(3, 7, bias=False, dtype=dtype)
        self.fail_forward = fail_forward
        self.with_mtp = mtp
        self.upcast_logits = upcast_logits
        self.forward_calls = []

    def get_lm_head(self):
        return self.lm_head

    def forward(
        self,
        input_ids,
        position_ids,
        use_cache,
        return_dict=None,
        logits_to_keep=None,
        **kwargs,
    ):
        self.forward_calls.append((return_dict, logits_to_keep))
        hidden = self.hidden.expand(input_ids.shape[0], -1, -1)
        logits = self.lm_head(hidden)
        if self.upcast_logits:
            logits = logits.float()
        if self.fail_forward:
            raise RuntimeError("model forward failed")
        mtp_hidden_states = [hidden * 0.5] if self.with_mtp else None
        return _ContractOutput(
            logits=logits,
            mtp_logits=(
                [
                    self.lm_head(state).float()
                    if self.upcast_logits
                    else self.lm_head(state)
                    for state in mtp_hidden_states
                ]
                if mtp_hidden_states
                else None
            ),
        )


@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize("shifted", (False, True))
@pytest.mark.parametrize("weighted", (False, True))
def test_loss_statistics_use_ce_targets_without_changing_gradients(monkeypatch, chunked, shifted, weighted):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    baseline = _ContractModel(mtp=True)
    measured = copy.deepcopy(baseline)
    labels = torch.tensor([[1, 2, -100, 4]])
    boundaries = torch.tensor([0, 2, 4], dtype=torch.int32)
    weights = torch.tensor([[0.25, 2.0, 0.0, 0.5]])

    def run(model, collect):
        inputs = {"input_ids": torch.ones_like(labels), "labels": labels.clone(),
                  "cu_seq_lens_q": boundaries}
        if weighted:
            inputs["loss_scale"] = weights.clone()
        backend = _backend(enabled=chunked, mtp=True)
        if shifted:
            backend.label_offset = 0
        return backend.compute_loss(
            model, inputs,
            return_outputs=True, num_items_in_batch=19, collect_loss_stats=collect,
        )

    original, _ = run(baseline, False)
    observed, outputs = run(measured, True)
    original.backward()
    observed.backward()
    torch.testing.assert_close(observed, original, rtol=0, atol=0)
    for reference_param, measured_param in zip(baseline.parameters(), measured.parameters()):
        torch.testing.assert_close(measured_param.grad, reference_param.grad, rtol=0, atol=0)

    # Independently enumerate the targets that remain inside each packed sample.
    expected_labels = labels if shifted else torch.tensor([[2, -100, 4, -100]])
    logits = F.linear(measured.hidden.detach(), measured.lm_head.weight.detach())
    token_ce = F.cross_entropy(logits.flatten(0, 1), expected_labels.flatten(), reduction="none")
    if weighted:
        target_weights = weights if shifted else F.pad(weights[..., 1:], (0, 1))
        token_ce = token_ce * target_weights.flatten()
    expected_sum = token_ce.sum()
    torch.testing.assert_close(outputs.loss_stats[0], expected_sum)
    assert outputs.loss_stats[1].item() == (3 if shifted else 2)
    assert not outputs.loss_stats.requires_grad


def test_chunked_loss_restores_lm_head_forward_after_model_error():
    model = _ContractModel(fail_forward=True)
    real_lm_head = model.lm_head

    assert "lm_head" not in vars(model)
    with pytest.raises(RuntimeError, match="model forward failed"):
        _backend().compute_loss(model, _batch())

    assert "lm_head" not in vars(model)
    assert model._modules["lm_head"] is real_lm_head
    assert model.lm_head is real_lm_head
    assert model.lm_head(model.hidden).shape == (1, 4, 7)


def test_chunked_loss_bypass_preserves_lm_head_registration():
    class InspectModel(_ContractModel):
        def forward(self, *args, **kwargs):
            assert self._modules["lm_head"] is real_lm_head
            assert isinstance(self.lm_head, nn.Identity)
            assert (
                tuple(name for name, _ in self.named_parameters())
                == parameter_names
            )
            assert tuple(self.state_dict()) == state_dict_keys
            return super().forward(*args, **kwargs)

    model = InspectModel()
    backend = _backend()
    real_lm_head = model.lm_head
    parameter_names = tuple(name for name, _ in model.named_parameters())
    state_dict_keys = tuple(model.state_dict())

    outputs, hidden_states = backend._forward_for_lm_loss(
        model,
        {
            "input_ids": torch.ones(2, 4, dtype=torch.long),
            "position_ids": torch.arange(4).unsqueeze(0),
            "use_cache": False,
        },
        use_chunked_loss=True,
    )

    assert outputs.logits is None
    assert len(hidden_states) == 1
    torch.testing.assert_close(hidden_states[0], model.hidden.expand(2, -1, -1))
    assert real_lm_head.calls == 0
    assert "lm_head" not in vars(model)
    assert model._modules["lm_head"] is real_lm_head
    assert model.lm_head is real_lm_head

    reference_hidden = model.hidden.detach().clone().requires_grad_()
    reference_weight = real_lm_head.weight.detach().clone().requires_grad_()
    reference_logits = F.linear(reference_hidden.expand(2, -1, -1), reference_weight)
    reference_grads = torch.autograd.grad(
        reference_logits.square().sum(), (reference_hidden, reference_weight)
    )
    logits = model.lm_head(hidden_states[0])
    torch.testing.assert_close(logits, reference_logits)
    logits.square().sum().backward()
    torch.testing.assert_close(model.hidden.grad, reference_grads[0])
    torch.testing.assert_close(real_lm_head.weight.grad, reference_grads[1])


def test_chunked_loss_noops_nested_lm_head():
    class NestedModel(TurboModel, nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.lm_head = nn.Linear(3, 7, bias=False)

        def get_lm_head(self):
            return self.language_model.lm_head

        def forward(self, hidden_states, return_dict=None):
            return _ContractOutput(
                logits=self.language_model.lm_head(hidden_states)
            )

    model = NestedModel()
    hidden_states = torch.randn(1, 4, 3)

    outputs, captured = _backend()._forward_for_lm_loss(
        model,
        {"hidden_states": hidden_states},
        use_chunked_loss=True,
    )

    assert outputs.logits is None
    assert len(captured) == 1
    assert captured[0] is hidden_states


def test_chunked_loss_uses_head_input_before_logits_upcast():
    model = _ContractModel(upcast_logits=True, dtype=torch.bfloat16)

    total, outputs = _backend().compute_loss(
        model, _batch(), return_outputs=True
    )

    labels = _batch()["labels"]
    shifted_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
    reference = F.cross_entropy(
        model.lm_head(model.hidden).float().flatten(0, 1),
        shifted_labels.flatten(),
        reduction="sum",
    ) / (shifted_labels != -100).sum()

    assert outputs.logits is None
    assert torch.allclose(total, reference)


def test_chunked_loss_rejects_diffusion_training():
    with pytest.raises(NotImplementedError, match="diffusion training"):
        _backend().compute_diffusion_loss(None, {})


def test_eval_uses_regular_logits_path():
    model = _ContractModel()
    model.eval()

    loss, outputs = _backend().compute_loss(model, _batch(), return_outputs=True)

    assert loss.ndim == 0
    assert outputs.logits is not None
    assert model.forward_calls == [(None, None)]
    assert model.lm_head.calls == 1


@pytest.mark.parametrize("chunked", [False, True])
def test_swift_token_weights_reach_backend_gradients(chunked):
    model = _ContractModel()
    batch = _batch()
    batch["attention_mask"] = torch.ones_like(batch["labels"])
    batch["loss_scale"] = torch.tensor([[1.0, 0.0, 0.25, 2.0]])
    inputs = bridge_swift_inputs(batch)
    loss = _backend(enabled=chunked).compute_loss(model, inputs)

    logits = model.lm_head(model.hidden)[0, :-1]
    token_ce = F.cross_entropy(logits, torch.tensor([2, 3, 4]), reduction="none")
    expected = (token_ce[1] * 0.25 + token_ce[2] * 2.0) / 3
    torch.testing.assert_close(loss, expected)
    parameters = (model.hidden, model.lm_head.weight)
    loss.backward()
    for parameter, grad in zip(parameters, torch.autograd.grad(expected, parameters)):
        torch.testing.assert_close(parameter.grad, grad)


def test_backend_rejects_transposed_token_weights():
    batch = _batch()
    batch["loss_scale"] = torch.ones_like(batch["labels"].T)
    with pytest.raises(ValueError, match="loss_scale must have the same shape as labels"):
        _backend().compute_loss(_ContractModel(), batch)


def test_main_and_mtp_losses_are_aggregated_on_chunked_path():
    model = _ContractModel(mtp=True)
    backend = _backend(mtp=True, scaling=0.2)

    total, outputs = backend.compute_loss(model, _batch(), return_outputs=True)
    assert model.forward_calls == [(True, None)]
    assert model.lm_head.calls == 0
    assert outputs.logits is None
    assert outputs.mtp_logits is None

    labels = _batch()["labels"]
    main_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
    mtp_labels = F.pad(labels, (0, 2), value=-100)[..., 2:]
    main_ref = F.cross_entropy(
        model.lm_head(model.hidden).float().flatten(0, 1),
        main_labels.flatten(),
        reduction="sum",
    ) / (main_labels != -100).sum()
    mtp_ref = F.cross_entropy(
        model.lm_head(model.hidden * 0.5).float().flatten(0, 1),
        mtp_labels.flatten(),
        reduction="sum",
    ) / (mtp_labels != -100).sum()

    assert len(outputs.mtp_loss) == 1
    assert torch.allclose(outputs.main_loss, main_ref)
    assert torch.allclose(outputs.mtp_loss[0], mtp_ref)
    assert torch.allclose(total, main_ref + mtp_ref * 0.2)

    total.backward()
    assert model.hidden.grad is not None
    assert model.lm_head.weight.grad is not None


def test_main_and_mtp_losses_are_aggregated_on_regular_path():
    model = _ContractModel(mtp=True)
    model.eval()
    backend = _backend(mtp=True, scaling=0.2)

    total, outputs = backend.compute_loss(model, _batch(), return_outputs=True)

    labels = _batch()["labels"]
    main_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
    mtp_labels = F.pad(labels, (0, 2), value=-100)[..., 2:]
    main_ref = F.cross_entropy(
        model.lm_head(model.hidden).float().flatten(0, 1),
        main_labels.flatten(),
        reduction="sum",
    ) / (main_labels != -100).sum()
    mtp_ref = F.cross_entropy(
        model.lm_head(model.hidden * 0.5).float().flatten(0, 1),
        mtp_labels.flatten(),
        reduction="sum",
    ) / (mtp_labels != -100).sum()

    assert model.forward_calls == [(None, None)]
    assert outputs.logits is not None
    assert len(outputs.mtp_loss) == 1
    assert torch.allclose(outputs.main_loss, main_ref)
    assert torch.allclose(outputs.mtp_loss[0], mtp_ref)
    assert torch.allclose(total, main_ref + mtp_ref * 0.2)

    total.backward()
    assert model.hidden.grad is not None
    assert model.lm_head.weight.grad is not None


def test_zero_mtp_scale_keeps_diagnostics_but_excludes_mtp_from_total():
    model = _ContractModel(mtp=True)

    total, outputs = _backend(mtp=True, scaling=0.0).compute_loss(
        model, _batch(), return_outputs=True
    )

    assert len(outputs.mtp_loss) == 1
    assert outputs.mtp_loss_scaled.item() == 0.0
    assert torch.allclose(total, outputs.main_loss)


@pytest.mark.parametrize("adapter", ["lf", "swift"])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("num_items", [None, 6, torch.tensor(6)])
def test_flattened_mtp_loss_matches_independent_rows(
    monkeypatch, adapter, chunked, num_items
):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    input_ids = torch.tensor([[1, 2, 3, 4], [2, 4, 5, 6]])
    inputs = {
        "input_ids": input_ids.clone(),
        "labels": input_ids.clone(),
        "attention_mask": torch.ones_like(input_ids),
    }
    if adapter == "lf":
        from torchturbo.adapters.llamafactory_v0.patches import _normalize_training_features

        _normalize_training_features(
            inputs,
            cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.int32),
            max_length=4,
            num_dummy_tokens=0,
            original_first_length=4,
            padding_side="right",
        )
    else:
        from torchturbo.adapters.msswift.inputs_bridging import bridge_swift_inputs

        inputs = bridge_swift_inputs(inputs)

    # Keep physical padding so its hidden-state gradients must also stay zero.
    for key, value in (("input_ids", 0), ("labels", -100), ("position_ids", 0)):
        inputs[key] = F.pad(inputs[key], (0, 2), value=value)
    model = _ContractModel(mtp=True)
    model.hidden = nn.Parameter(torch.randn(1, 10, 3))
    reference_hidden = model.hidden.detach().clone().requires_grad_()
    reference_weight = model.lm_head.weight.detach().clone().requires_grad_()
    row_hidden = reference_hidden[:, :8].reshape(2, 4, 3)

    reference_losses = []
    for shift, scale in ((1, 1.0), (2, 0.5)):
        row_labels = F.pad(input_ids, (0, shift), value=-100)[:, shift:]
        normalizer = num_items if num_items is not None else (row_labels != -100).sum()
        reference_losses.append(
            F.cross_entropy(
                F.linear(row_hidden * scale, reference_weight).flatten(0, 1),
                row_labels.flatten(),
                reduction="sum",
            ) / normalizer
        )
    reference_total = reference_losses[0] + 0.2 * reference_losses[1]
    reference_grads = torch.autograd.grad(
        reference_total, (reference_hidden, reference_weight)
    )

    total, outputs = _backend(enabled=chunked, mtp=True).compute_loss(
        model, inputs, return_outputs=True, num_items_in_batch=num_items
    )
    total.backward()

    torch.testing.assert_close(total, reference_total)
    torch.testing.assert_close(outputs.main_loss, reference_losses[0])
    torch.testing.assert_close(outputs.mtp_loss[0], reference_losses[1])
    torch.testing.assert_close(model.hidden.grad, reference_grads[0])
    torch.testing.assert_close(model.lm_head.weight.grad, reference_grads[1])


@pytest.mark.parametrize("sp_size", [1, 2, 3])
@pytest.mark.parametrize("label_offset", [1, 0])
def test_packed_mtp_targets_respect_short_sequences_and_sp_shards(monkeypatch, sp_size, label_offset):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: sp_size)
    backend = _backend(mtp=True)
    backend.label_offset = label_offset
    rows = [torch.tensor([10, 11, 12]), torch.tensor([20]), torch.tensor([30, 31, -100, 33, 34])]
    # Non-ignored tail labels exercise masking from cu, independently of the adapter.
    labels = torch.cat([*rows, torch.tensor([90, 91, 92])]).unsqueeze(0)
    original_labels = labels.clone()
    cu = torch.tensor([0, 3, 4, 9], dtype=torch.int32)
    predictions = [torch.empty(1, 12 // sp_size, 1) for _ in range(6)]

    loss_scale = torch.arange(1, 1 + labels.shape[-1], dtype=torch.float32).unsqueeze(0)
    for rank in range(sp_size):
        shifted_labels, normalizers, shifted_loss_scale = backend._prepare_loss_labels(
            predictions,
            labels,
            sp_size=sp_size,
            sp_group=None,
            sp_rank=rank,
            num_items_in_batch=None,
            cu_seq_lens=cu,
            loss_scale=loss_scale,
        )
        for shift, (actual, normalizer, weights) in enumerate(
                zip(shifted_labels, normalizers, shifted_loss_scale), label_offset):
            expected = torch.full_like(labels, -100)
            expected_weights = torch.zeros_like(loss_scale)
            offset = 0
            for row in rows:
                if shift < row.numel():
                    expected[0, offset : offset + row.numel() - shift] = row[shift:]
                    expected_weights[0, offset : offset + row.numel() - shift] = (
                        loss_scale[0, offset + shift : offset + row.numel()])
                offset += row.numel()
            expected_normalizer = (expected != -100).sum().clamp(min=1) * sp_size
            expected_shard = expected.chunk(sp_size, dim=1)[rank]
            expected_weights[expected == -100] = 0.0
            expected_weight_shard = expected_weights.chunk(sp_size, dim=1)[rank]

            torch.testing.assert_close(actual, expected_shard)
            torch.testing.assert_close(normalizer, expected_normalizer)
            torch.testing.assert_close(weights, expected_weight_shard)

    torch.testing.assert_close(labels, original_labels)


@pytest.mark.parametrize("chunked", [False, True])
def test_pre_shifted_eos_matches_token_count_loss_and_gradient(monkeypatch, chunked):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    model = _ContractModel(mtp=True)
    reference = copy.deepcopy(model)
    # Both samples supervise EOS at their final logit. MTP must never
    # borrow the second sample's first target for the first sample.
    labels = torch.tensor([[-100, 6, 4, 6]])
    num_items = labels.ne(-100).sum()
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": labels,
              "cu_seq_lens_q": torch.tensor([0, 2, 4], dtype=torch.int32)}
    backend = _backend(enabled=chunked, mtp=True)
    backend.label_offset = 0
    loss, outputs = backend.compute_loss(
        model, inputs, num_items_in_batch=num_items, return_outputs=True, collect_loss_stats=True,
    )
    main = F.cross_entropy(reference.lm_head(reference.hidden).flatten(0, 1), labels.flatten())
    mtp = F.cross_entropy(
        reference.lm_head(reference.hidden * 0.5).flatten(0, 1),
        torch.tensor([6, -100, 6, -100]), reduction="sum",
    ) / num_items
    expected = main + 0.2 * mtp
    loss.backward()
    expected.backward()
    loss_sum, token_count = outputs.loss_stats
    assert token_count.item() == num_items.item() == 3
    torch.testing.assert_close(loss_sum / token_count, outputs.main_loss)
    torch.testing.assert_close(outputs.main_loss, main)
    torch.testing.assert_close(outputs.mtp_loss[0], mtp)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(model.hidden.grad, reference.hidden.grad)
    torch.testing.assert_close(model.lm_head.weight.grad, reference.lm_head.weight.grad)


@pytest.mark.parametrize("count", [33, torch.tensor(33)])
def test_global_token_normalizer_quantizes_to_sp_multiple(monkeypatch, count):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 208)
    monkeypatch.setattr(
        importlib.import_module("torchturbo.engine.backends.fsdp2.backend"),
        "slice_input_tensor", lambda tensor, **kwargs: tensor.chunk(16, dim=1)[0],
    )
    _, normalizers, _ = _backend()._prepare_loss_labels(
        [torch.empty(1, 8, 1)], torch.zeros(1, 128, dtype=torch.long),
        sp_size=16, sp_group=None, sp_rank=0, num_items_in_batch=count,
    )
    assert float(normalizers[0]) == pytest.approx(32 / 208)


def test_chunk_loss_lm_head_detached_fallback_receives_positional_input(monkeypatch):
    import torchturbo.engine.backends.fsdp2.backend as backend_module

    class FakeFSDPLinear(nn.Linear):
        def set_reshard_after_forward(self, value, recurse=False):
            self.reshard_after_forward = value

    lm_head = FakeFSDPLinear(3, 7, bias=False)
    model = SimpleNamespace(
        get_lm_head=lambda: lm_head,
    )
    reference = torch.randn(1, 4, 3)
    calls = []

    def fake_register(module, method_name):
        original = getattr(module, method_name)

        def wrapped(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        setattr(module, method_name, wrapped)

    monkeypatch.setattr(backend_module, "FSDPModule", FakeFSDPLinear)
    monkeypatch.setattr(
        backend_module, "register_fsdp_forward_method", fake_register
    )

    weight, prepared_reference, anchor = _backend()._prepare_chunk_loss_lm_head(
        model, reference
    )

    assert calls == [(reference,)]
    assert weight is lm_head.weight
    assert prepared_reference is reference
    assert anchor.shape == ()
    assert anchor.requires_grad is lm_head.weight.requires_grad


def test_chunk_loss_lm_head_differentiable_input_uses_no_fallback_anchor(monkeypatch):
    import torchturbo.engine.backends.fsdp2.backend as backend_module

    class FakeFSDPLinear(nn.Linear):
        def set_reshard_after_forward(self, value, recurse=False):
            self.reshard_after_forward = value

    lm_head = FakeFSDPLinear(3, 7, bias=False)
    model = SimpleNamespace(
        get_lm_head=lambda: lm_head,
    )
    reference = torch.randn(1, 4, 3, requires_grad=True)
    calls = []

    def fake_register(module, method_name):
        original = getattr(module, method_name)

        def wrapped(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        setattr(module, method_name, wrapped)

    monkeypatch.setattr(backend_module, "FSDPModule", FakeFSDPLinear)
    monkeypatch.setattr(
        backend_module, "register_fsdp_forward_method", fake_register
    )

    weight, prepared_reference, anchor = _backend()._prepare_chunk_loss_lm_head(
        model, reference
    )

    assert calls == [(reference,)]
    assert weight is lm_head.weight
    assert prepared_reference is reference
    assert anchor.shape == ()
    assert not anchor.requires_grad


def test_chunk_loss_lm_head_post_backward_follows_weight_gradient(monkeypatch):
    import torchturbo.engine.backends.fsdp2.backend as backend_module

    events = []
    lm_head = None

    class RegisterPostBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, reference):
            return reference

        @staticmethod
        def backward(ctx, grad):
            events.append(lm_head.weight.grad is not None)
            return grad

    class FakeFSDPLinear(nn.Linear):
        def set_reshard_after_forward(self, value, recurse=False):
            self.reshard_after_forward = value

    lm_head = FakeFSDPLinear(3, 7, bias=False)

    class Model(_ContractModel):
        def __init__(self):
            super().__init__(mtp=True)
            self.lm_head = lm_head

    def fake_register(module, method_name):
        original = getattr(module, method_name)

        def wrapped(reference):
            return original(RegisterPostBackward.apply(reference))

        setattr(module, method_name, wrapped)

    monkeypatch.setattr(backend_module, "FSDPModule", FakeFSDPLinear)
    monkeypatch.setattr(
        backend_module, "register_fsdp_forward_method", fake_register
    )

    model = Model()
    loss, _ = _backend(mtp=True).compute_loss(
        model, _batch(), return_outputs=True
    )
    loss.backward()

    assert events == [True]
    assert model.hidden.grad is not None
    assert lm_head.weight.grad is not None
