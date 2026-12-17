"""Exercise the complete reduced text graph against the isolated oracle."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM


TOLERANCES = {
    torch.float32: {"forward": (2e-6, 2e-5), "gradients": (3e-6, 3e-5), "weights": (2e-6, 2e-5)},
    torch.bfloat16: {"forward": (3e-3, 1e-2), "gradients": (5e-3, 3e-2), "weights": (8e-4, 1e-2)},
}
FP32_SUFFIXES = (
    "_fn", "_base", "_scale", "head.weight", "attn_sink",
    "compressor.wkv.weight", "compressor.wgate.weight", "ffn.gate.bias",
)


def _observe(model, trace):
    def save(name, tensor):
        trace[name] = tensor.detach().clone()

    def observe_shared(_module, args):
        save("shared.kv", args[9])
        save("shared.index_k", args[10])
        save("shared.topk", args[11])

    model.engram_hash.register_forward_hook(lambda _, args, value: save("engram.rows", value[:, :, 0, 0]))
    model.layers[1].engram.register_forward_hook(lambda _, args, value: save("engram.output", value))
    model.layers[2].attn.pre_attention_ops.register_forward_pre_hook(observe_shared)
    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}."

        def block(_module, _args, value, prefix=prefix):
            save(prefix + "stream", value[0])
            save(prefix + "pre_mix", value[1])

        def gate(_module, _args, value, prefix=prefix):
            weights, ids = value
            save(prefix + "probabilities", weights.unsqueeze(0))
            save(prefix + "routed", ids.unsqueeze(0))

        def attn_input(_module, args, prefix=prefix):
            save(prefix + "attention_input", args[0])

        layer.register_forward_hook(block)
        layer.ffn.gate.register_forward_hook(gate)
        layer.attn.register_forward_pre_hook(attn_input)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_reduced_model_matches_independent_training_reference(config, tmp_path, dtype, record_property):
    text = config.text_config
    text.n_routed_experts = 3
    text.gate_temp = 1.25
    torch.manual_seed(1806)
    model = AutoModelForCausalLM.from_config(config)
    model.train()
    parameters = dict(model.named_parameters())
    bf16_compute = [name for name in parameters if dtype == torch.bfloat16 and not name.endswith(FP32_SUFFIXES)]
    with torch.no_grad():
        for name in bf16_compute:
            parameters[name].copy_(parameters[name].bfloat16())
        for layer in model.layers:
            layer.ffn.gate.bias.copy_(torch.tensor([0.01, -0.01, 0.0]))

    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 2]])
    targets = ids.clone()
    targets[0, 2] = -100
    targets[0, -1] = -100
    spans = ((0, 5), (5, 8))
    segments = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0]])
    assert sum(int((targets[0, a + 1:b] != -100).sum()) for a, b in spans) == 5
    initial = {name: value.detach().clone() for name, value in parameters.items()}
    trainable = [name for name, value in parameters.items() if value.requires_grad]
    input_path = tmp_path / "oracle_input.pt"
    reference_path = tmp_path / "oracle_results.pt"
    repeat_path = tmp_path / "oracle_repeat.pt"
    oracle = Path(__file__).with_name("reference_native.py")
    torch.save({
        "config": text.to_dict(), "weights": initial, "trainable": trainable, "bf16_compute": bf16_compute,
        "samples": [ids[0, a:b] for a, b in spans],
        "labels": [targets[0, a:b] for a, b in spans],
    }, input_path)
    for target in (reference_path, repeat_path):
        subprocess.run([sys.executable, "-I", str(oracle), str(input_path), str(target)],
                       check=True, timeout=60)
    expected = torch.load(reference_path, map_location="cpu", weights_only=True)
    repeated = torch.load(repeat_path, map_location="cpu", weights_only=True)
    torch.testing.assert_close(expected, repeated, atol=0, rtol=0)
    record_property("reference_sha256", hashlib.sha256(oracle.read_bytes()).hexdigest())
    record_property("serialized_input_sha256", hashlib.sha256(input_path.read_bytes()).hexdigest())
    record_property("effective_tokens", 5)
    record_property("reference_repeat_exact", True)
    contract = dict(TOLERANCES[dtype])
    gradient_atol, gradient_rtol = contract["gradients"]
    contract["updates"] = (gradient_atol * 0.01, gradient_rtol)
    record_property("contract", json.dumps(contract))

    metrics = {}

    def compare(name, actual, expected, category):
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
        atol, rtol = contract[category] if expected.is_floating_point() else (0, 0)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol,
                                   msg=lambda message: f"step {step} {name}: {message}")
        if actual.numel():
            delta = (actual.float() - expected.float()).abs()
            metrics[name] = {
                "shape": list(actual.shape), "dtype": str(actual.dtype), "max_abs": delta.max().item(),
                "max_rel": (delta / expected.float().abs().clamp_min(1e-6)).max().item(),
            }

    observed = {}
    _observe(model, observed)
    optimizer = torch.optim.SGD(parameters.values(), lr=0.01)
    previous_reference = initial
    bounds = torch.tensor([0, 5, 8], dtype=torch.int32)
    for step, reference in enumerate(expected, 1):
        observed.clear()
        metrics.clear()
        optimizer.zero_grad(set_to_none=True)
        processed = model.on_prepare_inputs({
            "input_ids": ids, "labels": targets, "cu_seq_lens_q": bounds, "cu_seq_lens_k": bounds,
            "max_length_q": 5, "max_length_k": 5,
        })
        torch.testing.assert_close(processed["attention_mask"], segments, atol=0, rtol=0)
        torch.testing.assert_close(processed["position_ids"], positions, atol=0, rtol=0)
        torch.testing.assert_close(processed["labels"], targets, atol=0, rtol=0)
        compute_parameters = {name: parameters[name].bfloat16() for name in bf16_compute}
        actual = torch.func.functional_call(model, compute_parameters, (), processed)
        compare("loss", actual.loss, reference["loss"], "forward")
        offset = 0
        for (begin, end), (logits, trace) in zip(spans, reference["samples"]):
            compare(f"sample{begin}.logits", actual.logits[0, begin:end], logits, "forward")
            for key, value in trace.items():
                if key.startswith("shared."):
                    sample_value = observed[key][0, offset:offset + len(value)]
                else:
                    sample_value = observed[key][0, begin:end]
                compare(f"sample{begin}.{key}", sample_value, value, "forward")
            for token, selected in enumerate(observed["shared.topk"][0, begin:end]):
                compare(f"sample{begin}.token{token}.topk", selected[selected >= 0],
                        torch.arange(offset, offset + (token + 1) // 2), "forward")
            offset += (end - begin) // 2
        actual.loss.backward()
        assert {name for name, value in parameters.items() if value.grad is not None} == reference["gradients"].keys()
        for name, grad in reference["gradients"].items():
            compare(f"grad.{name}", parameters[name].grad, grad, "gradients")
        assert parameters["layers.1.attn.compressor.wkv.weight"].grad.abs().max() > 0
        assert parameters["layers.1.engram.wkv.weight"].grad.abs().max() > 0
        before = {name: value.detach().clone() for name, value in parameters.items()}
        optimizer.step()
        changed = set()
        for name, param in parameters.items():
            compare(f"parameter.{name}", param.detach(), reference["weights"][name], "weights")
            update = param.detach() - before[name]
            reference_update = reference["weights"][name] - previous_reference[name]
            compare(f"update.{name}", update, reference_update, "updates")
            if torch.count_nonzero(update):
                changed.add(name)
            if not param.requires_grad:
                torch.testing.assert_close(param, initial[name], atol=0, rtol=0)
        assert {"head.weight", "layers.1.engram.wkv.weight",
                "layers.1.attn.compressor.wkv.weight"} <= changed
        previous_reference = reference["weights"]
        record_property(f"step_{step}_metrics", json.dumps(metrics, sort_keys=True))


def test_indexer_selects_highest_scoring_causal_same_sample_block(model):
    indexer = model.layers[1].attn.indexer
    indexer.index_topk = 1
    q = torch.zeros((1, 8, 2, 4))
    q[..., 0] = 1
    weights = torch.tensor([1.0, 0.5]).expand(1, 8, 2)
    keys = torch.zeros((1, 3, 4))
    keys[0, :, 0] = torch.tensor([1.0, 3.0, 2.0])
    mask = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2]])
    selection, _ = indexer._select_blocks(q, weights, keys, None, mask, positions)
    torch.testing.assert_close(selection.flatten(), torch.tensor([-1, 0, 0, 1, 1, -1, 2, 2]),
                               atol=0, rtol=0)


def test_indexer_pads_when_candidate_pool_has_fewer_blocks_than_topk(model):
    indexer = model.layers[1].attn.indexer
    indexer.index_topk = 3
    q = torch.ones(1, 8, 2, 4)
    weights = torch.ones(1, 8, 2)
    keys = torch.arange(1.0, 5.0).view(1, 4, 1).expand(1, 4, 4)
    mask = torch.ones(1, 8, dtype=torch.long)
    positions = torch.arange(8).unsqueeze(0)
    candidates = torch.zeros(1, 8, 4, dtype=torch.bool)
    candidates[:, 3:, [1, 3]] = True

    selected, _ = indexer._select_blocks(q, weights, keys, candidates, mask, positions)

    valid = selected >= 0
    assert candidates.gather(-1, selected.clamp_min(0))[valid].all()
    assert (selected[~valid] == -1).all()
    assert (selected[:, :3] == -1).all()
    assert selected[0, 3, valid[0, 3]].tolist() == [1]
    assert selected[0, -1, valid[0, -1]].tolist() == [1, 3]
