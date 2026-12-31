"""Flash-Next single-layer MTP conditioning and joint training on packed samples."""

import json
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.backends.fsdp2.checkpoint.weight_loader import DistParamLoader
from torchturbo.engine.backends.fsdp2.checkpoint.weight_saver import ShardedParamManager
from torchturbo.engine.config import EngineConfig, ParameterGroup
from torchturbo.engine.core import TorchTurboEngine
from torchturbo.models.modules.attention.ulysses import (
    patch_forward_for_sp_input_slicing,
)
from torchturbo.models.qwen4_exp.model import TurboQwen4ExpForConditionalGeneration
from torchturbo.models.qwen4_exp.modeling_qwen4_exp import (
    MtpLayerHC,
    Qwen4ExpForConditionalGeneration,
)

from .test_model import _small_config


@pytest.fixture
def model(monkeypatch, cpu_ops):
    monkeypatch.setattr(import_module("torchturbo.runtime.runtime"), "_SELECTED_RUNTIME", cpu_ops.device_runtime)
    torch.manual_seed(27)
    config = _small_config()
    config.text_config.num_hidden_layers = 1
    config.text_config.layer_types = ["full_attention"]
    config.text_config.ple_layer_ids = []
    config.text_config.mtp_num_hidden_layers = 1
    config.image_token_id = 20
    config._attn_implementation = "sdpa"
    return TurboQwen4ExpForConditionalGeneration(config).train()


def _batch():
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    text = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5])
    height = torch.tensor([0, 1, 1, 2, 0, 1, 2, 2, 3, 4])
    width = torch.tensor([0, 1, 2, 2, 0, 1, 2, 3, 3, 4])
    return {
        "input_ids": torch.tensor([[3, 20, 20, 6, 7, 8, 20, 20, 11, 12]]),
        "position_ids": torch.stack([text, text, height, width]).unsqueeze(1),
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": 6,
        "max_length_k": 6,
    }


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_mtp_initialized_with_text_config(device: str) -> None:
    config = _small_config()
    config.text_config.mtp_num_hidden_layers = 1
    config.text_config.initializer_range = 0.07
    torch.manual_seed(27)
    with torch.device(device):
        model = TurboQwen4ExpForConditionalGeneration(config)

    assert model.mtp.config.layer_types == ["full_attention"]
    assert model.mtp.config.ple_layer_ids == []
    assert config.text_config.num_hidden_layers == 4
    assert config.text_config.ple_layer_ids == [2]
    assert all(parameter.device.type == device for parameter in model.mtp.parameters())
    if device == "meta":
        model.to_empty(device="cpu")
        model.initialize_weights()

    assert torch.count_nonzero(model.mtp.pre_fc_norm_embedding.weight) == 0
    assert torch.count_nonzero(model.mtp.pre_fc_norm_hidden.weight) == 0
    mlp = model.mtp.layers[0].mlp
    assert mlp.experts.gate_up_proj.std().item() == pytest.approx(0.07, rel=0.02)
    assert mlp.experts.down_proj.std().item() == pytest.approx(0.07, rel=0.02)
    assert mlp.gate.weight.std().item() == pytest.approx(0.07, rel=0.15)


def test_mtp_uses_flash_next_checkpoint_names(model):
    assert type(model.mtp) is MtpLayerHC
    keys = model.mtp.state_dict()
    assert {key.split(".", 1)[0] for key in keys} == {
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "fc_embedding",
        "fc_hidden",
        "layers",
        "hyper_connection_mixer",
    }
    assert "layers.0.self_attn.q_proj.weight" in keys
    assert list(keys) == [name for name, _ in model.mtp.named_parameters()]


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "per_expert"])
def test_flash_next_mtp_checkpoint_round_trip(model, node_group, cpu_ops, tmp_path, fused):
    original = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    if not fused:
        prefix = "mtp.layers.0.mlp.experts"
        for index, combined in enumerate(original.pop(f"{prefix}.gate_up_proj")):
            gate, up = combined.chunk(2)
            original[f"{prefix}.{index}.gate_proj.weight"] = gate.clone()
            original[f"{prefix}.{index}.up_proj.weight"] = up.clone()
        for index, down in enumerate(original.pop(f"{prefix}.down_proj")):
            original[f"{prefix}.{index}.down_proj.weight"] = down.clone()
    save_file(original, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(original, "model.safetensors")})
    )

    mesh = init_device_mesh("cpu", (1, 1), mesh_dim_names=("edp", "ep"))
    ep = {"ep_size": 1, "ep_rank": 0, "ep_group": mesh["ep"].get_group()}
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.config = EngineConfig()
    backend.get_ep_info = lambda: ep
    backend.get_sp_info = lambda: {"sp_group": None}
    backend._replace_modules(model, model.get_default_parallel_plan())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(float("nan"))

    converter = model.get_weight_converter({"ep": ep}, str(tmp_path))
    runtime = cpu_ops.device_runtime
    loader = DistParamLoader(model, tmp_path, 0, mesh, mesh["edp"], runtime, False, converter)
    loader.load_weights()
    saver = ShardedParamManager(model, 0, mesh, converter, runtime, path=tmp_path)
    with torch.no_grad():
        exported = saver.get_local_hf_state_dict()
    torch.testing.assert_close(exported, original, rtol=0, atol=0)


def test_mtp_uses_replaced_hidden_projection(model):
    batch = _batch()
    draft = model.mtp
    draft.fc_hidden = torch.nn.Linear(64, 64, bias=False)
    output = model(**batch, use_cache=False)
    output.mtp_logits[0].square().mean().backward()
    assert draft.fc_hidden.weight.grad.norm() > 0


def test_mtp_runs_inside_the_model_only_during_training(model):
    batch = _batch()
    trained = model(**batch, use_cache=False)
    assert model.forward.__func__ is Qwen4ExpForConditionalGeneration.forward
    assert len(trained.mtp_logits) == 1
    backbone = model.model(**batch, use_cache=False)
    torch.testing.assert_close(trained.logits, model.lm_head(backbone.last_hidden_state))
    assert trained.mtp_logits[0].shape == trained.logits.shape

    model.eval()
    with torch.no_grad():
        evaluated = model(**batch, use_cache=False)
    assert evaluated.mtp_logits is None
    torch.testing.assert_close(evaluated.logits, trained.logits)


def test_mtp_uses_final_decoder_streams_before_the_mixer(model: TurboQwen4ExpForConditionalGeneration) -> None:
    text = model.model.language_model
    with (
        patch.object(text.hyper_connection_mixer, "forward", wraps=text.hyper_connection_mixer.forward) as mixer,
        patch.object(model.mtp, "forward", wraps=model.mtp.forward) as draft,
    ):
        outputs = model(**_batch(), use_cache=False, output_hidden_states=True)
    streams = mixer.call_args.args[0]
    draft.assert_called_once()
    assert draft.call_args.kwargs["hidden_states"] is streams
    assert draft.call_args.kwargs["embed_tokens"] is text.embed_tokens
    assert draft.call_args.kwargs["rotary_emb"] is text.rotary_emb
    assert streams.requires_grad
    assert outputs.hidden_states[-1].shape == streams.shape[:-1] + (text.config.hidden_size,)
    torch.testing.assert_close(outputs.logits, model.lm_head(text.hyper_connection_mixer(streams)))

    model.eval()
    evaluated = model.model(**_batch(), use_cache=False)
    assert evaluated.hc_hidden_states is None


def test_mtp_masks_single_token_samples_and_tail_padding(
    model: TurboQwen4ExpForConditionalGeneration,
) -> None:
    model.config.text_config.pad_token_id = 17
    cu = torch.tensor([0, 1, 4], dtype=torch.int32)
    input_ids = torch.tensor([[4, 5, 6, 7, 17, 17]])
    position_ids = torch.tensor([[0, 0, 1, 2, 0, 1]])
    text = model.model.language_model
    with (
        patch.object(text.embed_tokens, "forward", wraps=text.embed_tokens.forward) as embed,
        patch.object(text.rotary_emb, "forward", wraps=text.rotary_emb.forward) as rotary,
    ):
        model(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=3,
            max_length_k=3,
            use_cache=False,
        )
    torch.testing.assert_close(embed.call_args.args[0], torch.tensor([[17, 6, 7, 17, 17, 17]]))
    torch.testing.assert_close(rotary.call_args.args[1], torch.tensor([[1, 1, 2, 3, 1, 2]]))


def test_mtp_belongs_to_the_language_model_parameter_group(model):
    groups = model.get_parameter_groups()
    assert dict(groups[ParameterGroup.MTP]) == dict(
        model.mtp.named_parameters(prefix="mtp")
    )
    names = {name for name, _ in groups[ParameterGroup.LANGUAGE_MODEL]}
    assert names == {
        name for name, _ in model.named_parameters() if not name.startswith("model.visual.")
    }


def test_engine_disables_mtp_before_model_construction():
    config = _small_config()
    config.text_config.mtp_num_hidden_layers = 1
    config.text_config.mtp = {"num_hidden_layers": 1, "layer_types": ["full_attention"]}
    with TurboQwen4ExpForConditionalGeneration.init_context(config, EngineConfig()):
        assert config.num_nextn_predict_layers == 0
        assert config.text_config.mtp["num_hidden_layers"] == 0
    config._attn_implementation = "sdpa"
    model = TurboQwen4ExpForConditionalGeneration(config)
    assert model.mtp is None
    groups = model.get_parameter_groups()
    assert "lm_head.weight" in dict(groups[ParameterGroup.LANGUAGE_MODEL])


def test_flash_next_rejects_multiple_mtp_layers():
    config = _small_config()
    config.text_config.mtp_num_hidden_layers = 2
    with pytest.raises(ValueError, match="at most one MTP layer"):
        Qwen4ExpForConditionalGeneration(config)


def test_mtp_eval_accepts_embeds_without_input_ids(model):
    batch = _batch()
    batch["inputs_embeds"] = model.get_input_embeddings()(batch.pop("input_ids"))
    model.eval()
    with torch.no_grad():
        assert model(**batch, use_cache=False).mtp_logits is None


@pytest.mark.parametrize("axes", [1, 3, 4])
def test_mtp_text_positions_match_repeated_mrope_coordinates(model, axes):
    batch = _batch()
    positions = batch.pop("position_ids")[0]
    expected = model(**batch, position_ids=positions, use_cache=False)
    repeated = positions.expand(axes, -1, -1)
    rotary_emb = model.model.language_model.rotary_emb
    with patch.object(rotary_emb, "forward", wraps=rotary_emb.forward) as rotary:
        actual = model(**batch, position_ids=repeated, use_cache=False)
    torch.testing.assert_close(rotary.call_args.args[1], repeated[-3:] + 1)
    torch.testing.assert_close(actual.mtp_logits, expected.mtp_logits)


def test_mtp_uses_explicit_mrope_positions(model: TurboQwen4ExpForConditionalGeneration) -> None:
    batch = _batch()
    expected = model(**batch, use_cache=False)
    batch["position_ids"] = batch["position_ids"][1:]
    actual = model(**batch, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.mtp_logits, expected.mtp_logits)


@pytest.mark.parametrize("logits_to_keep, rows", [(2, slice(-2, None)), (torch.tensor([0, 5]), [0, 5])])
def test_mtp_matches_main_logit_selection_in_tuple_output(model, logits_to_keep, rows):
    batch = _batch()
    full = model(**batch, use_cache=False)
    actual = model(**batch, use_cache=False, logits_to_keep=logits_to_keep, return_dict=False)
    torch.testing.assert_close(actual, (full.logits[:, rows], [full.mtp_logits[0][:, rows]]))


def test_mtp_preserves_hc_streams_when_config_requests_tuple_output(model):
    batch = _batch()
    expected = model(**batch, use_cache=False)
    model.config.return_dict = False
    model.config.text_config.return_dict = False
    actual = model(**batch, use_cache=False)
    torch.testing.assert_close(actual, (expected.logits, expected.mtp_logits))


@pytest.mark.parametrize("rank", [0, 1])
def test_mtp_shifts_across_ranks_but_not_between_samples(
    model: TurboQwen4ExpForConditionalGeneration, rank: int
) -> None:
    model.config.text_config.pad_token_id = 17
    batch = _batch()
    # Rank 0 needs the first token and mRoPE coordinates from rank 1.
    batch["input_ids"][0, 5] = 8
    batch["position_ids"][:, 0, 5] = torch.tensor([1, 1, 2, 0])
    # A real token within the sample can have the same ID as padding.
    batch["input_ids"][0, 6] = 17
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    batch["cu_seq_lens_q"] = batch["cu_seq_lens_k"] = cu
    batch["max_length_q"] = batch["max_length_k"] = 4
    positions = batch["position_ids"]
    sp = {"sp_group": None, "sp_size": 2, "sp_rank": rank}
    text = model.model.language_model
    shard = slice(rank * 5, (rank + 1) * 5)
    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch.object(type(text), "forward", wraps=type(text).forward) as forward,
        patch.object(text.embed_tokens, "forward", wraps=text.embed_tokens.forward) as embed,
        patch.object(text.rotary_emb, "forward", wraps=text.rotary_emb.forward) as rotary,
        patch.object(text.layers[0], "forward", return_value=torch.randn(1, 5, 256)),
        patch.object(model.mtp.layers[0], "forward", return_value=torch.randn(1, 5, 256)) as draft,
    ):
        patch_forward_for_sp_input_slicing(model.get_sequence_parallel_input_slicing_spec(), **sp)
        model.on_parallelized({"sp": sp})
        assert model.mtp.forward.__wrapped__ is MtpLayerHC.forward
        model(**batch, use_cache=False)

    assert draft.call_args.kwargs["cu_seq_lens_q"] is cu
    assert draft.call_args.args[0].shape[1] == 5
    local = forward.call_args.kwargs
    assert local["cu_seq_lens_q"] is cu
    torch.testing.assert_close(local["position_ids"], positions[..., shard])
    torch.testing.assert_close(local["inputs_embeds"], text.embed_tokens(batch["input_ids"][:, shard]))

    expected_ids = torch.tensor([[20, 20, 6, 17, 8, 17, 20, 17, 17, 17]])
    expected_positions = torch.tensor(
        [
            [1, 2, 3, 4, 1, 2, 3, 4, 5, 6],
            [1, 1, 2, 3, 2, 2, 2, 3, 4, 5],
            [1, 2, 2, 3, 0, 2, 3, 4, 4, 5],
        ]
    ).unsqueeze(1)
    torch.testing.assert_close(embed.call_args.args[0], expected_ids[:, shard])
    torch.testing.assert_close(rotary.call_args.args[1], expected_positions[..., shard])


@pytest.mark.parametrize("rank", [0, 1])
def test_mtp_uses_engine_moe_runtime_inputs(model, node_group, rank: int) -> None:
    batch = _batch()
    batch["cu_seq_lens_q"] = batch["cu_seq_lens_k"] = torch.tensor([0, 4, 8], dtype=torch.int32)
    batch["max_length_q"] = batch["max_length_k"] = 4
    sp = {"sp_group": None, "sp_size": 2, "sp_rank": rank}
    backend = object.__new__(FSDP2Backend)
    backend.config = EngineConfig()
    backend.get_ep_info = lambda: {"ep_size": 1, "ep_group": torch.distributed.group.WORLD}
    backend.get_sp_info = lambda: sp
    backend._replace_modules(model, model.get_default_parallel_plan())
    patch_forward_for_sp_input_slicing(model.get_sequence_parallel_input_slicing_spec(), **sp)
    model.on_parallelized({"sp": sp})
    engine = object.__new__(TorchTurboEngine)
    engine._get_parallel_context = lambda: {"sp": sp}

    backbone = model.model.language_model.layers[0]
    draft = model.mtp.layers[0]
    for parameter in draft.mlp.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    with (
        patch("torch.distributed.get_world_size", side_effect=lambda group=None: 2 if group is None else 1),
        patch.object(backbone, "forward", return_value=torch.randn(1, 5, 256)),
        patch.object(draft.self_attn, "forward", return_value=(torch.zeros(1, 5, 64), None)),
    ):
        engine._prepare_moe_runtime(model, batch, gradient_accumulation_steps=1)
        outputs = model(**batch, use_cache=False)

    shard = slice(rank * 5, (rank + 1) * 5)
    assert draft.mlp._runtime_inputs is backbone.mlp._runtime_inputs
    torch.testing.assert_close(draft.mlp._runtime_inputs.padding_mask, (torch.arange(10) >= 8)[None, shard])
    outputs.mtp_logits[0].square().mean().backward()
    assert draft.mlp.router.weight.grad.norm() > 0


def test_hf_hc_fusion_and_shifted_mrope(model):
    batch = _batch()
    text = model.model.language_model
    draft = model.mtp
    hc = torch.randn(1, 10, 4, 64) * torch.tensor([0.1, 1.0, 3.0, 8.0]).view(1, 1, 4, 1)
    with patch.object(text.layers[0], "forward", return_value=hc.flatten(-2)):
        actual = model(**batch, use_cache=False)

    next_ids = torch.tensor([[20, 20, 6, 0, 8, 20, 20, 11, 12, 0]])
    positions = batch["position_ids"][1:, :, [1, 2, 3, 3, 5, 6, 7, 8, 9, 9]]
    positions[..., [3, 9]] += 1
    embeddings = text.embed_tokens(next_ids)
    token_norm = draft.pre_fc_norm_embedding
    hidden_norm = draft.pre_fc_norm_hidden
    token = F.rms_norm(embeddings, (64,), 1 + token_norm.weight, token_norm.eps)
    hidden = F.rms_norm(hc, (64,), eps=hidden_norm.eps) * (1 + hidden_norm.weight.view(4, 64))
    fused = F.linear(hidden, draft.fc_hidden.weight) + F.linear(token, draft.fc_embedding.weight).unsqueeze(-2)
    block = draft.layers[0](
        fused.flatten(-2),
        position_embeddings=text.rotary_emb(embeddings, positions),
        cu_seq_lens_q=batch["cu_seq_lens_q"],
    )
    expected = model.lm_head(draft.hyper_connection_mixer(block))
    torch.testing.assert_close(actual.mtp_logits[0], expected)


def _backend(*, detach_heads, chunked=False):
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.rank = 0
    backend.config = EngineConfig.from_dict(
        {
            "mtp": {"enabled": True, "loss_scaling_factor": 0.2, "detach_heads": detach_heads},
            "loss_chunk": {"enabled": chunked, "chunk_size": 3},
        }
    )
    backend._init_mesh = lambda sp_size, ep_size: None
    backend._shard_model = lambda model, plan: model
    backend.prefetch_manager = SimpleNamespace(setup=lambda model: None)
    backend.get_ep_info = lambda: {"ep_size": 1}
    backend.get_sp_info = lambda: {"sp_size": 1, "sp_rank": 0, "sp_group": None}
    return backend


def test_detached_draft_logits_only_update_mtp(model):
    backend = _backend(detach_heads=True)
    model = backend.setup_model(model, sp_size=1, ep_size=1)
    backend.apply_parallel_plan(model)
    outputs = model(**_batch(), use_cache=False)
    outputs.mtp_logits[0].square().mean().backward()
    assert model.mtp.fc_hidden.weight.grad.norm() > 0
    assert all(name.startswith("mtp.") for name, param in model.named_parameters() if param.grad is not None)


@pytest.mark.parametrize("chunked", [False, True], ids=["regular", "chunked"])
@pytest.mark.parametrize("detach_heads", [False, True], ids=["joint", "detached"])
def test_packed_joint_loss_and_gradients(model, chunked, detach_heads):
    batch = _batch()
    text = model.model.language_model
    labels = batch["input_ids"].clone()
    image_mask = labels == model.config.image_token_id
    labels[image_mask] = -100
    image_embeds = torch.randn(1, 10, text.config.hidden_size)

    # A VL template can supply fused embeddings beside the original token IDs.
    # The backbone consumes these, and the draft uses its shared lookup on the IDs.
    def fused_embeddings():
        return torch.where(image_mask.unsqueeze(-1), image_embeds, text.embed_tokens(batch["input_ids"]))

    reference_embeds = fused_embeddings()
    main, draft, targets = [], [], []
    for start, stop in ((0, 4), (4, 10)):
        length = stop - start
        cu = torch.tensor([0, length], dtype=torch.int32)
        out = model(
            input_ids=batch["input_ids"][:, start:stop],
            inputs_embeds=reference_embeds[:, start:stop],
            position_ids=batch["position_ids"][..., start:stop],
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=length,
            max_length_k=length,
            use_cache=False,
        )
        main.append(out.logits[0, :-1])
        draft.append(out.mtp_logits[0][0, :-2])
        targets.append(labels[0, start:stop])
    main_ce = F.cross_entropy(torch.cat(main), torch.cat([sample[1:] for sample in targets]))
    draft_ce = F.cross_entropy(torch.cat(draft), torch.cat([sample[2:] for sample in targets]))
    expected = main_ce + 0.2 * draft_ce
    main_parameters = (
        text.embed_tokens.weight,
        text.layers[0].self_attn.q_proj.weight,
        model.lm_head.weight,
    )
    draft_parameters = (
        model.mtp.fc_hidden.weight,
        model.mtp.fc_embedding.weight,
        model.mtp.layers[0].self_attn.q_proj.weight,
    )
    parameters = main_parameters + draft_parameters
    auxiliary_grads = torch.autograd.grad(draft_ce, parameters, retain_graph=True)
    assert all(grad.norm() > 0 for grad in auxiliary_grads)
    assert auxiliary_grads[0][model.config.image_token_id].norm() > 0
    if detach_heads:
        main_grads = torch.autograd.grad(main_ce, main_parameters, retain_graph=True)
        draft_grads = torch.autograd.grad(0.2 * draft_ce, draft_parameters)
        expected_grads = main_grads + draft_grads
    else:
        expected_grads = torch.autograd.grad(expected, parameters)

    backend = _backend(detach_heads=detach_heads, chunked=chunked)
    model = backend.setup_model(model, sp_size=1, ep_size=1)
    backend.apply_parallel_plan(model)
    batch["inputs_embeds"] = fused_embeddings()
    loss, outputs = backend.compute_loss(model, {**batch, "labels": labels}, return_outputs=True)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(outputs.main_loss, main_ce)
    torch.testing.assert_close(outputs.mtp_loss, [draft_ce])
    loss.backward()
    for parameter, expected_grad in zip(parameters, expected_grads, strict=True):
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-6, rtol=1e-5)
