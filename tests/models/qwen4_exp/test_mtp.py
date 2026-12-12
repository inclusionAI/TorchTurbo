"""Flash-Next single-layer MTP conditioning and joint training on packed samples."""

from importlib import import_module

import pytest
import torch
from torch.nn import functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.models.qwen4_exp.model import TurboQwen4ExpForConditionalGeneration
from torchturbo.models.qwen4_exp.modeling_qwen4_exp import MtpLayerHC
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

from .test_model import _patch_cpu_qsa, _small_config


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    _patch_cpu_qsa(monkeypatch)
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
        "cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 6, "max_length_k": 6,
    }


def test_mtp_keeps_checkpoint_parameter_names(model):
    keys = model.mtp.state_dict()
    assert {key.split(".", 1)[0] for key in keys} == {
        "pre_fc_norm_embedding", "pre_fc_norm_hidden", "fc_embedding", "fc_hidden",
        "layers", "hyper_connection_mixer",
    }
    assert list(keys) == [name for name, _ in model.mtp.named_parameters()]


def test_mtp_inputs_shift_before_sp_slicing(model, monkeypatch):
    batch = _batch()
    inputs = (
        batch["input_ids"], batch["position_ids"], batch["cu_seq_lens_q"],
        model.config.text_config.pad_token_id or 0,
    )
    full = model._mtp_forwarder._prepare_mtp_inputs(*inputs)
    next_ids, next_positions, valid = full
    # Row 3 ends a packed sample. Row 4 needs the first token on SP rank 1.
    assert not valid[0, 3] and valid[0, 4]
    torch.testing.assert_close(next_ids[:, 4], batch["input_ids"][:, 5])
    torch.testing.assert_close(next_positions[..., 4], batch["position_ids"][..., 5])

    owners = (model, TurboQwen4ExpForConditionalGeneration(model.config))
    group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    for rank, owner in enumerate(owners):
        owner.on_parallelized({"sp": {"sp_group": group, "sp_size": 2, "sp_rank": rank}})
    for owner, shard in zip(owners, (slice(0, 5), slice(5, 10)), strict=True):
        torch.testing.assert_close(owner._mtp_forwarder._prepare_mtp_inputs(*inputs), tuple(x[..., shard] for x in full))

    model.on_parallelized({"sp": {"sp_group": None, "sp_size": 1, "sp_rank": 0}})
    torch.testing.assert_close(model._mtp_forwarder._prepare_mtp_inputs(*inputs), full)
    torch.testing.assert_close(owners[1]._mtp_forwarder._prepare_mtp_inputs(*inputs), tuple(x[..., 5:] for x in full))


def test_hf_hc_fusion_and_shifted_mrope(model):
    batch = _batch()
    draft = model.mtp
    assert type(draft) is MtpLayerHC
    text = model.model.language_model
    # Vary branch amplitudes so per-stream RMS differs from normalizing all of 4H.
    hc = torch.randn(1, 10, 4, 64) * torch.tensor([0.1, 1.0, 3.0, 8.0]).view(1, 1, 4, 1)
    captured = {}

    def capture_block(_layer, args, kwargs):
        captured.update(fused=args[0], rotary=kwargs["position_embeddings"])

    layer_inputs = []
    with (
        draft.register_forward_pre_hook(lambda _layer, args: layer_inputs.append(args)),
        draft.layers[0].register_forward_pre_hook(capture_block, with_kwargs=True),
    ):
        model._mtp_forwarder._forward_mtp(
            model, hc.flatten(-2), batch["input_ids"], batch["position_ids"],
            cu_seq_lens_q=batch["cu_seq_lens_q"], cu_seq_lens_k=batch["cu_seq_lens_k"],
        )
    assert len(layer_inputs) == 1
    inputs_embeds, previous_hidden_state = layer_inputs[0]
    torch.testing.assert_close(previous_hidden_state, hc.flatten(-2))

    # HF v5.26.0 MtpLayerHC normalizes by branch; MTPCandidateGenerator supplies
    # the next token and its positions. A sample's last row has no next token.
    rows = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8])
    embeddings = text.embed_tokens(batch["input_ids"][:, rows + 1])
    torch.testing.assert_close(inputs_embeds[:, rows], embeddings)
    e_norm = draft.pre_fc_norm_embedding
    h_norm = draft.pre_fc_norm_hidden
    token = F.rms_norm(embeddings, (64,), 1 + e_norm.weight, e_norm.eps)
    hidden = F.rms_norm(hc[:, rows], (64,), eps=h_norm.eps) * (1 + h_norm.weight.view(4, 64))
    fused = F.linear(hidden, draft.fc_hidden.weight) + F.linear(token, draft.fc_embedding.weight).unsqueeze(-2)
    torch.testing.assert_close(captured["fused"][:, rows], fused.flatten(-2))
    expected_rope = text.rotary_emb(embeddings, batch["position_ids"][1:, :, rows + 1])
    for actual, expected in zip(captured["rotary"], expected_rope, strict=True):
        torch.testing.assert_close(actual[:, rows], expected)


@pytest.mark.parametrize("chunked", [False, True], ids=["regular", "chunked"])
def test_packed_joint_loss_and_gradients(model, chunked):
    batch = _batch()
    # A VL template can supply fused embeddings beside the original token IDs.
    # The backbone consumes these, and the draft uses its shared lookup on the IDs.
    batch["inputs_embeds"] = torch.randn(1, 10, model.config.text_config.hidden_size)
    labels = batch["input_ids"].clone()
    labels[labels == model.config.image_token_id] = -100
    main, draft, targets = [], [], []
    for start, stop in ((0, 4), (4, 10)):
        length = stop - start
        cu = torch.tensor([0, length], dtype=torch.int32)
        out = model(input_ids=batch["input_ids"][:, start:stop], inputs_embeds=batch["inputs_embeds"][:, start:stop],
                    position_ids=batch["position_ids"][..., start:stop],
                    cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=length, max_length_k=length, use_cache=False)
        main.append(out.logits[0, :-1])
        draft.append(out.mtp_logits[0][0, :-2])
        targets.append(labels[0, start:stop])
    main_ce = F.cross_entropy(torch.cat(main), torch.cat([sample[1:] for sample in targets]))
    draft_ce = F.cross_entropy(torch.cat(draft), torch.cat([sample[2:] for sample in targets]))
    expected = main_ce + 0.2 * draft_ce
    text = model.model.language_model
    parameters = (text.embed_tokens.weight, text.layers[0].self_attn.q_proj.weight,
                  model.lm_head.weight, model.mtp.fc_hidden.weight, model.mtp.fc_embedding.weight)
    auxiliary_grads = torch.autograd.grad(draft_ce, parameters, retain_graph=True)
    assert all(grad.norm() > 0 for grad in auxiliary_grads)
    assert auxiliary_grads[0][model.config.image_token_id].norm() > 0
    expected_grads = torch.autograd.grad(expected, parameters)

    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.rank = 0
    backend.config = EngineConfig.from_dict({
        "mtp": {"enabled": True, "loss_scaling_factor": 0.2},
        "loss_chunk": {"enabled": chunked, "chunk_size": 3},
    })
    backend.get_sp_info = lambda: {"sp_size": 1, "sp_rank": 0, "sp_group": None}
    loss, outputs = backend.compute_loss(model, {**batch, "labels": labels}, return_outputs=True)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(outputs.main_loss, main_ce)
    torch.testing.assert_close(outputs.mtp_loss, [draft_ce])
    loss.backward()
    for parameter, expected_grad in zip(parameters, expected_grads, strict=True):
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-6, rtol=1e-5)
