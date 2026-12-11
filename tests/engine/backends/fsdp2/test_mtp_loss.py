"""Forward-boundary gradient isolation through the loss returned to the trainer."""

import importlib
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.models.base import TurboModel
from torchturbo.models.deepseek_v4.mtp import DeepseekV4MTPCausalLMOutputWithPast
from torchturbo.models.modules import LMHead, project_draft_logits
from torchturbo.ops import get_or_create_ops
from torchturbo.parallel import FSDPParallelPlan, FSDPPlanSpec
from torchturbo.runtime.cpu import CpuRuntime


class _PredictorModel(TurboModel, nn.Module):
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
        mtp_detach_heads: bool = False,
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
            draft_input = draft_input.detach() if mtp_detach_heads else draft_input
            draft_embed = self.embed(input_ids)
            draft_embed = draft_embed.detach() if mtp_detach_heads else draft_embed
            first = self.mtp(draft_input + draft_embed)
            draft_logits = [
                project_draft_logits(self.lm_head, state, detach=mtp_detach_heads)
                for state in (first, self.mtp(first))
            ]
        loss = None
        if labels is not None:
            components = [
                F.cross_entropy(output[:, :-shift].flatten(0, 1), labels[:, shift:].flatten())
                for shift, output in enumerate([logits, *draft_logits], 1)
            ]
            loss = components[0] + 0.4 * sum(components[1:])
        return DeepseekV4MTPCausalLMOutputWithPast(
            loss=loss, logits=logits, mtp_logits=draft_logits,
        )


def test_detach_heads_requires_prepared_lm_head():
    model = _PredictorModel()
    with pytest.raises(RuntimeError, match=r"mtp_detach_heads=True.*LMHead\.prepare\(model\).*Linear"):
        model(input_ids=torch.tensor([[1, 2, 3, 4]]), mtp_detach_heads=True)


def test_nested_lm_head_routes_only_draft_rows():
    class Backbone(nn.Module):
        def forward(self, inputs):
            return SimpleNamespace(last_hidden_state=inputs, mtp_hidden_states=[inputs * 2, inputs * 3])

    class NestedHeadModel(TurboModel, nn.Module):
        def get_lm_head(self):
            return self.language_model.lm_head

        def forward(self, inputs, mtp_detach_heads=False):
            output = self.model(inputs)
            main = output.last_hidden_state
            first, second = output.mtp_hidden_states
            head = self.get_lm_head()
            # A second main projection between two draft heads must still train the tied weight.
            logits = (
                head(main),
                project_draft_logits(head, first[:, 1:, :], detach=mtp_detach_heads),
                head(main[:, 1:, :]),
                project_draft_logits(head, second[:, [2, 0], :], detach=mtp_detach_heads),
            )
            return logits, output.mtp_hidden_states

    model = NestedHeadModel()
    model.model = Backbone()
    model.language_model = nn.Module()
    model.language_model.lm_head = nn.Linear(3, 7)
    embedding = nn.Embedding(7, 3)
    head = model.get_lm_head()
    head.weight = embedding.weight
    bias = head.bias
    inputs = torch.randn(1, 4, 3, requires_grad=True)
    params = (inputs, embedding.weight, bias)
    reference = (
        F.linear(inputs, embedding.weight, bias),
        F.linear((inputs * 2)[:, 1:, :], embedding.weight.detach(), bias.detach()),
        F.linear(inputs[:, 1:, :], embedding.weight, bias),
        F.linear((inputs * 3)[:, [2, 0], :], embedding.weight.detach(), bias.detach()),
    )
    expected = torch.autograd.grad(sum(t.sum() for t in reference), params)
    hook = Mock(return_value=None)
    with head.register_forward_hook(hook):
        LMHead.prepare(model)
        logits, states = model(inputs, mtp_detach_heads=True)
    assert hook.call_count == 4
    assert model.get_lm_head() is head
    assert type(head) is LMHead
    assert head.weight is embedding.weight and head.bias is bias
    torch.testing.assert_close(logits, reference)
    torch.testing.assert_close(torch.autograd.grad(sum(t.sum() for t in logits), params), expected)
    # A caller projecting the returned state has its own, ordinary autograd boundary.
    assert type(states[0]) is torch.Tensor
    external = head(states[0]).sum()
    assert torch.autograd.grad(external, head.weight)[0].abs().sum() > 0


def test_lm_head_adaptation_preserves_custom_projection():
    class ScaledHead(nn.Linear):
        def forward(self, inputs):
            return super().forward(inputs) * 2

    head = ScaledHead(3, 7)
    model = nn.Module()
    model.lm_head = head
    LMHead.prepare(model)
    assert model.lm_head is head and type(head) is ScaledHead
    inputs = torch.randn(2, 3)
    expected = F.linear(inputs, head.weight, head.bias) * 2
    torch.testing.assert_close(head(inputs), expected)
    with pytest.raises(RuntimeError, match="ScaledHead"):
        project_draft_logits(head, inputs, detach=True)


@pytest.mark.parametrize("detach", [False, True])
def test_project_draft_logits_compiles_fullgraph(detach):
    model = nn.Module()
    model.lm_head = nn.Linear(3, 7)
    LMHead.prepare(model)
    inputs = torch.randn(2, 3)
    compiled = torch.compile(project_draft_logits, fullgraph=True, backend="eager")
    logits = compiled(model.lm_head, inputs, detach=detach)
    torch.testing.assert_close(logits, model.lm_head(inputs))
    assert logits.requires_grad == (not detach)


@pytest.mark.parametrize("lora", [False, True], ids=["linear", "lora"])
def test_chunked_ce_reuses_prepared_mtp_head(backend, monkeypatch, lora):
    model = _PredictorModel()
    peft_config = None
    if lora:
        pytest.importorskip("peft")
        from transformers import PretrainedConfig

        from torchturbo.engine.peft.lora import LMHeadLoRA

        model.config = PretrainedConfig()
        peft_config = {"r": 2, "target_modules": ["lm_head"], "init_lora_weights": False}
    backend.config.mtp.enabled = True
    backend.config.loss_chunk.enabled = True
    monkeypatch.setattr(backend, "_init_mesh", lambda plan: None)
    monkeypatch.setattr(backend, "_shard_model", lambda model, plan: model)
    monkeypatch.setattr(backend, "get_ep_info", lambda: {"ep_size": 1})
    model = backend.prepare_model(model, peft_config=peft_config)

    head = model.get_lm_head()
    assert isinstance(head, LMHeadLoRA if lora else LMHead)
    inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "mtp_detach_heads": True}
    projected = []

    def check_bypassed_head(module, args):
        assert isinstance(module.get_lm_head(), nn.Identity)
        assert head in dict(module.named_modules()).values()

    with head.register_forward_pre_hook(lambda module, args: projected.append(args[0])):
        before = model(**inputs)
        assert len(projected) == 3
        with model.register_forward_pre_hook(check_bypassed_head):
            _, states = backend._forward_for_lm_loss(model, inputs, use_chunked_loss=True)
            assert len(projected) == 3
            torch.testing.assert_close(states, projected)
            assert model.get_lm_head() is head
            with (
                pytest.raises(RuntimeError, match="interrupted"),
                model.backbone.register_forward_pre_hook(Mock(side_effect=RuntimeError("interrupted"))),
            ):
                backend._forward_for_lm_loss(model, inputs, use_chunked_loss=True)
        assert model.get_lm_head() is head
        assert len(projected) == 3
        after = model(**inputs)
        assert len(projected) == 6
    torch.testing.assert_close(after.logits, before.logits)
    torch.testing.assert_close(after.mtp_logits, before.mtp_logits)


def test_bailing_tail_ownership_includes_only_draft_lora():
    peft = pytest.importorskip("peft")
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM

    model = object.__new__(TurboBailingMoeV3ForCausalLM)
    nn.Module.__init__(model)
    model.config = TurboBailingMoeV3ForCausalLM.config_class(num_hidden_layers=1)
    decoder = nn.Module()
    model.model = decoder
    decoder.config = model.config
    decoder.num_nextn_predict_layers = 1
    decoder.layers = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])
    wrapped = peft.get_peft_model(
        model, peft.LoraConfig(r=1, target_modules=["model.layers.0", "model.layers.1"])
    )
    draft = decoder.layers[-1]
    owned = {p for _, p in wrapped.get_parameter_groups()[ParameterGroup.MTP] if p.requires_grad}
    assert owned == {draft.lora_A["default"].weight, draft.lora_B["default"].weight}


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
    LMHead.prepare(model)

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
def test_detached_loss_replays_backbone_and_backpropagates_once(backend, monkeypatch, chunked, use_reentrant):
    backend.config.loss_chunk.enabled = chunked
    backend.config.activation_checkpointing.enabled = True
    backend.config.activation_checkpointing.use_reentrant = use_reentrant
    model = _PredictorModel()
    reference = deepcopy(model)
    checkpointed = FSDPPlanSpec(activation_checkpoint=True)
    plan = FSDPParallelPlan(plan={"backbone": checkpointed, "lm_head": checkpointed})
    monkeypatch.setattr(backend, "_init_mesh", lambda plan: None)
    monkeypatch.setattr(backend, "_shard_model", lambda model, plan: model)
    monkeypatch.setattr(backend, "get_ep_info", lambda: {"ep_size": 1})
    backend.prepare_model(model, parallel_plan=plan)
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
def test_direct_labeled_forward_and_engine_loss_isolate_draft_gradients(backend, chunked):
    backend.config.loss_chunk.enabled = chunked
    model = _PredictorModel()
    LMHead.prepare(model)
    ids = torch.tensor([[1, 2, 3, 4]])
    params = tuple(model.parameters())
    joint = model(input_ids=ids, labels=ids).loss
    (joint_context,) = torch.autograd.grad(joint, model.context)
    assert joint_context.abs().sum() > 0
    reference = model(input_ids=ids, labels=ids, detach_draft=True).loss
    expected = torch.autograd.grad(reference, params, allow_unused=True)

    direct = model(input_ids=ids, labels=ids, mtp_detach_heads=True).loss
    torch.testing.assert_close(direct, joint)
    direct.backward()
    torch.testing.assert_close(tuple(param.grad for param in params), expected)
    assert model.context.grad is None
    assert model.mtp.weight.grad.abs().sum() > 0

    loss = backend.compute_loss(model, dict(input_ids=ids, labels=ids))
    torch.testing.assert_close(loss, direct)
    torch.testing.assert_close(torch.autograd.grad(loss, params, allow_unused=True), expected)


@pytest.mark.parametrize("use_dora", [False, True])
def test_shared_head_lora_receives_only_main_gradients(backend, use_dora):
    peft = pytest.importorskip("peft")
    from transformers import PretrainedConfig

    from torchturbo.engine.peft import apply_peft
    from torchturbo.engine.peft.lora import LMHeadLoRA

    model = _PredictorModel()
    model.config = PretrainedConfig()
    wrapped = apply_peft(
        model,
        peft.LoraConfig(
            r=2, target_modules=["lm_head", "mtp"], init_lora_weights=False, use_dora=use_dora
        ),
    )
    assert isinstance(model.lm_head, LMHeadLoRA)
    if use_dora:
        with torch.no_grad():
            model.lm_head.lora_magnitude_vector["default"].weight.mul_(1.5)
    ids = torch.tensor([[1, 2, 3, 4]])
    native = wrapped(input_ids=ids, labels=ids)
    main = F.cross_entropy(native.logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    head = [p for p in model.lm_head.parameters() if p.requires_grad]
    draft = [p for _, p in wrapped.get_parameter_groups()[ParameterGroup.MTP] if p.requires_grad]
    expected_head = torch.autograd.grad(main, head, retain_graph=True)
    expected_draft = torch.autograd.grad(native.loss, draft)

    loss = backend.compute_loss(wrapped, dict(input_ids=ids, labels=ids))
    torch.testing.assert_close(loss, native.loss)
    actual = torch.autograd.grad(loss, head + draft)
    torch.testing.assert_close(actual, expected_head + expected_draft)


def test_all_linear_excludes_the_output_head():
    peft = pytest.importorskip("peft")
    from transformers import PretrainedConfig, PreTrainedModel

    from torchturbo.engine.peft import apply_peft

    class Model(TurboModel, PreTrainedModel):
        def __init__(self):
            super().__init__(PretrainedConfig())
            self.proj = nn.Linear(3, 3)
            self.lm_head = nn.Linear(3, 7)

    model = Model()
    head = model.get_output_embeddings()
    config = peft.LoraConfig(r=2, target_modules="all-linear")
    apply_peft(model, config)
    assert config.target_modules == {"proj"}
    assert model.lm_head is head
