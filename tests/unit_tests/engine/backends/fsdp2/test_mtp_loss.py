"""Forward-boundary gradient isolation through the loss returned to the trainer."""

import importlib
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.models.base import TurboModel
from torchturbo.models.modules.lm_head import LMHead
from torchturbo.ops import get_or_create_ops
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.runtime.cpu import CpuRuntime


@dataclass
class _PredictorOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    mtp_logits: list[torch.Tensor] | None = None


class _PredictorModel(TurboModel, nn.Module):
    _mtp_detach_heads: bool = False

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.embed = nn.Embedding(7, 3)
        self.backbone = nn.Sequential(nn.Linear(3, 3, bias=False), nn.Tanh())
        self.lm_head = nn.Linear(3, 7, bias=False)
        self.mtp = nn.Linear(3, 3, bias=False)
        self.context = nn.Parameter(torch.ones(3))

    def forward(
        self,
        input_ids,
        inputs_embeds=None,
        labels=None,
        detach_draft=False,
        **kwargs,
    ):
        hidden = self.embed(input_ids)
        if inputs_embeds is not None:
            hidden = hidden + inputs_embeds
        hidden = self.backbone(hidden)
        logits = self.lm_head(hidden)
        draft_input = hidden + self.context
        if detach_draft:
            # Eager reference with explicit detaches at all three boundaries.
            first = self.mtp(draft_input.detach() + self.embed(input_ids).detach())
            draft_logits = [
                F.linear(state, self.lm_head.weight.detach()) for state in (first, self.mtp(first))
            ]
        else:
            draft_embed = self.embed(input_ids)
            if self._mtp_detach_heads:
                draft_input = draft_input.detach()
                draft_embed = draft_embed.detach()
            first = self.mtp(draft_input + draft_embed)
            draft_logits = [
                self.lm_head(state, detach_weight=True) if self._mtp_detach_heads else self.lm_head(state)
                for state in (first, self.mtp(first))
            ]
        loss = None
        if labels is not None:
            components = [
                F.cross_entropy(output[:, :-shift].flatten(0, 1), labels[:, shift:].flatten())
                for shift, output in enumerate([logits, *draft_logits], 1)
            ]
            loss = components[0] + 0.4 * sum(components[1:])
        return _PredictorOutput(loss=loss, logits=logits, mtp_logits=draft_logits)


def test_prepare_preserves_nested_tied_head_and_hooks(backend):
    class NestedHeadModel(TurboModel, nn.Module):
        def get_lm_head(self):
            return self.language_model.lm_head

    model = NestedHeadModel()
    model.config = SimpleNamespace()
    model.language_model = nn.Module()
    head = model.language_model.lm_head = nn.Linear(3, 7)
    embedding = nn.Embedding(7, 3)
    head.weight = embedding.weight
    bias = head.bias
    inputs = torch.randn(1, 4, 3, requires_grad=True)
    params = (inputs, embedding.weight, bias)
    reference = (
        F.linear(inputs, embedding.weight, bias),
        F.linear(inputs * 2, embedding.weight.detach(), bias.detach()),
    )
    expected = torch.autograd.grad(sum(t.sum() for t in reference), params)
    hook = Mock(return_value=None)
    with head.register_forward_hook(hook):
        model = backend.setup_model(model, sp_size=1, ep_size=1)
        backend.apply_parallel_plan(model)
        logits = head(inputs), head(inputs * 2, detach_weight=True)
    assert hook.call_count == 2
    assert model.get_lm_head() is head
    assert type(head) is LMHead
    assert head.weight is embedding.weight and head.bias is bias
    torch.testing.assert_close(logits, reference)
    torch.testing.assert_close(torch.autograd.grad(sum(t.sum() for t in logits), params), expected)


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    config = EngineConfig.from_dict({
        "loss_chunk": {"chunk_size": 2},
        "mtp": {"enabled": True, "detach_heads": True, "loss_scaling_factor": 0.4},
    })
    backend = FSDP2Backend(config, CpuRuntime())
    monkeypatch.setattr(backend, "_init_mesh", lambda sp_size, ep_size: None)
    monkeypatch.setattr(backend, "_shard_model", lambda model, plan: model)
    monkeypatch.setattr(backend, "get_ep_info", lambda: {"ep_size": 1})
    backend.get_sp_info = lambda: {"sp_size": 1, "sp_group": None, "sp_rank": 0}
    return backend


@pytest.mark.parametrize("chunked, scale, freeze", [
    pytest.param(False, 0.4, None, id="regular"),
    pytest.param(True, 0.4, "main", id="frozen-main"),
    pytest.param(False, 0.4, "mtp", id="frozen-predictor"),
    pytest.param(True, 0.0, None, id="zero-draft-loss"),
])
def test_detached_loss_matches_gradient_accumulation(backend, chunked, scale, freeze):
    backend.config.loss_chunk.enabled = chunked
    backend.config.mtp.loss_scaling_factor = scale
    torch.manual_seed(2)
    model = _PredictorModel()
    model.requires_grad_(freeze != "main")
    model.mtp.requires_grad_(freeze != "mtp")
    reference = deepcopy(model)
    model = backend.setup_model(model, sp_size=1, ep_size=1)
    backend.apply_parallel_plan(model)

    ids = torch.tensor([[1, 2, 3, 4]])
    weights = torch.tensor([[0.0, 1.0, 0.25, 2.0]])
    batches = [(torch.tensor([[1, -100, 2, 6]]), 0.25), (ids, 1.5)]
    num_items = sum(int(labels[:, 1:].ne(-100).sum()) for labels, _ in batches)
    for labels, backward_scale in batches:
        source = torch.randn(1, 4, 3, requires_grad=freeze != "main")
        ref_source = source.detach().clone().requires_grad_(source.requires_grad)
        loss, outputs = backend.compute_loss(
            model,
            dict(input_ids=ids, inputs_embeds=source.sin(), labels=labels, loss_scale=weights),
            return_outputs=True,
            num_items_in_batch=num_items,
        )

        def reference_ce(logits, shift):
            flat_logits = logits[:, :-shift].flatten(0, 1)
            tokens = F.cross_entropy(flat_logits, labels[:, shift:].flatten(), reduction="none")
            return (tokens * weights[:, shift:].flatten()).sum() / num_items

        ref = reference(ids, inputs_embeds=ref_source.sin(), detach_draft=True)
        main = reference_ce(ref.logits, 1)
        components = [reference_ce(logits, shift) for shift, logits in enumerate(ref.mtp_logits, 2)]
        torch.testing.assert_close(outputs.mtp_loss, [value.detach() for value in components])
        assert all(not value.requires_grad for value in outputs.mtp_loss)
        expected = main + scale * sum(components) if scale else main
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(outputs.main_loss, main.detach())
        assert not outputs.main_loss.requires_grad

        (loss * backward_scale).backward()
        (expected * backward_scale).backward()
        torch.testing.assert_close(source.grad, ref_source.grad)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, msg=name)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_detached_loss_replays_backbone_and_backpropagates_once(backend, chunked, use_reentrant):
    backend.config.loss_chunk.enabled = chunked
    backend.config.activation_checkpointing.use_reentrant = use_reentrant
    model = _PredictorModel()
    reference = deepcopy(model)
    checkpointed = FSDPPlanSpec(activation_checkpoint=True)
    plan = FSDPParallelPlan(plan={"backbone": checkpointed, "lm_head": checkpointed})
    model = backend.setup_model(model, plan, sp_size=plan.sp_size, ep_size=plan.ep_size)
    backend.apply_parallel_plan(model, plan)
    assert isinstance(model.get_lm_head(), LMHead)
    backend.finalize_model_load(model)

    backbone_forward = Mock(return_value=None)
    model.backbone[0].register_forward_pre_hook(backbone_forward)
    backward_calls = Counter()

    def count_backward(module, args, output):
        if output.requires_grad:
            output.register_hook(lambda _: backward_calls.update([module]))

    model.backbone.register_forward_hook(count_backward)
    model.embed.register_forward_hook(count_backward)
    ids = torch.tensor([[1, 2, 3, 4]])
    loss = backend.compute_loss(model, dict(input_ids=ids, labels=ids))
    backbone_forward.assert_called_once()
    loss.backward()
    assert backbone_forward.call_count == 2
    assert backward_calls == {model.backbone: 1, model.embed: 1}
    reference(ids, labels=ids, detach_draft=True).loss.backward()
    torch.testing.assert_close(model.lm_head.weight.grad, reference.lm_head.weight.grad)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("detach_heads", [False, True])
def test_direct_forward_and_engine_loss_share_detach_policy(backend, chunked, detach_heads):
    backend.config.loss_chunk.enabled = chunked
    backend.config.mtp.detach_heads = detach_heads
    model = _PredictorModel()
    ids = torch.tensor([[1, 2, 3, 4]])
    params = tuple(model.parameters())
    reference = model(input_ids=ids, labels=ids, detach_draft=detach_heads).loss
    expected = torch.autograd.grad(reference, params, allow_unused=True)

    model = backend.setup_model(model, sp_size=1, ep_size=1)
    backend.apply_parallel_plan(model)
    direct = model(input_ids=ids, labels=ids).loss
    torch.testing.assert_close(direct, reference)
    direct.backward()
    torch.testing.assert_close(tuple(param.grad for param in params), expected)
    assert (model.context.grad is None) == detach_heads
    assert model.mtp.weight.grad.abs().sum() > 0

    batch = dict(input_ids=ids, labels=ids)
    loss = backend.compute_loss(model, batch)
    assert "mtp_detach_heads" not in batch
    torch.testing.assert_close(loss, direct)
    torch.testing.assert_close(torch.autograd.grad(loss, params, allow_unused=True), expected)


def test_lora_with_detached_mtp_isolates_adapter_gradients(backend):
    peft = pytest.importorskip("peft")
    from transformers import PretrainedConfig

    model = _PredictorModel()
    model.config = PretrainedConfig()
    wrapped = backend.setup_model(
        model,
        sp_size=1, ep_size=1,
        peft_config=peft.LoraConfig(
            r=2, target_modules=["backbone.0", "mtp"], init_lora_weights=False
        ),
    )
    wrapped = backend.apply_parallel_plan(wrapped)
    assert isinstance(model.lm_head, LMHead)
    assert not model.lm_head.weight.requires_grad
    backbone = (
        model.backbone[0].lora_A["default"].weight,
        model.backbone[0].lora_B["default"].weight,
    )
    draft = (model.mtp.lora_A["default"].weight, model.mtp.lora_B["default"].weight)
    mtp_params = wrapped.get_parameter_groups()[ParameterGroup.MTP]
    assert {p for _, p in mtp_params if p.requires_grad} == set(draft)

    ids = torch.tensor([[1, 2, 3, 4]])
    native = wrapped(input_ids=ids, labels=ids)
    main = F.cross_entropy(native.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    expected_backbone = torch.autograd.grad(main, backbone, retain_graph=True)
    expected_draft = torch.autograd.grad(native.loss, draft)

    loss = backend.compute_loss(wrapped, dict(input_ids=ids, labels=ids))
    torch.testing.assert_close(loss, native.loss)
    actual = torch.autograd.grad(loss, backbone + draft)
    torch.testing.assert_close(actual, expected_backbone + expected_draft)
