"""Independent, per-sequence PyTorch oracle for the L1 three-layer fixture."""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _rms(x, weight, eps):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(x.dtype)


def _frequencies(cfg, compressed):
    width = cfg["qk_rope_head_dim"]
    base = cfg["compress_rope_theta"] if compressed else cfg["rope_theta"]
    frequencies = [base ** (-2 * i / width) for i in range(width // 2)]
    if compressed and cfg["original_max_position_embeddings"]:
        length = cfg["original_max_position_embeddings"]
        bounds = [
            width * math.log(length / (turns * math.tau)) / (2 * math.log(base))
            for turns in (cfg["beta_fast"], cfg["beta_slow"])
        ]
        low, high = max(0, math.floor(bounds[0])), min(width - 1, math.ceil(bounds[1]))
        for i, frequency in enumerate(frequencies):
            ramp = min(1, max(0, (i - low) / max(1e-3, high - low)))
            frequencies[i] = frequency * (1 - ramp + ramp / cfg["rope_factor"])
    return torch.tensor(frequencies, dtype=torch.float32)


def _rotate(x, frequencies, positions, inverse=False):
    width = 2 * frequencies.numel()
    theta = torch.outer(positions.float(), frequencies)
    if x.ndim == 3:
        theta = theta[:, None]
    if inverse:
        theta = -theta
    real, imag = x.float()[..., -width:].unflatten(-1, (-1, 2)).unbind(-1)
    output = torch.stack(
        [real * theta.cos() - imag * theta.sin(), imag * theta.cos() + real * theta.sin()],
        dim=-1,
    ).flatten(-2)
    return torch.cat([x[..., :-width], output.to(x.dtype)], dim=-1)


def _mix(stream, prefix, w, cfg):
    count = stream.shape[-2]
    flat = stream.flatten(-2).float()
    rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"])
    raw = (flat @ w[prefix + "_fn"].float().T) * rstd
    pre, post, combination = raw.split([count, count, count * count], dim=-1)
    bases = w[prefix + "_base"].float().split([count, count, count * count])
    scales = w[prefix + "_scale"].float()
    eps = cfg["hc_eps"]
    carry = (combination * scales[2] + bases[2]).reshape(-1, count, count).softmax(-1) + eps
    for axis in [-2] + [-1, -2] * (cfg["hc_sinkhorn_iters"] - 1):
        carry = carry / (carry.sum(axis, keepdim=True) + eps)
    return (pre * scales[0] + bases[0]).sigmoid() + eps, 2 * (post * scales[1] + bases[1]).sigmoid(), carry


def _collapse(stream, coeff):
    return torch.einsum("tcd,tc->td", stream.float(), coeff).to(stream.dtype)


def _expand(x, residual, gain, carry):
    copies = torch.einsum("tij,tid->tjd", carry, residual.float())
    return (copies + gain[..., None] * x.float()[:, None]).to(residual.dtype)


def _engram(x, ids, p, cfg, layer):
    # The fixture's WordLevel vocabulary has a one-to-one compressed token map,
    # one bigram head, and bucket 17 (prime). Compute the hash with Python ints.
    rng = np.random.Generator(np.random.PCG64(10007 * layer))
    nbits = (2**63 - 1) // cfg["vocab_size"] // 2
    current, previous = [int(n) * 2 + 1 for n in rng.integers(0, nbits, size=2)]
    tokens = ids.tolist()
    previous_tokens = [cfg["engram_pad_token_id"], *tokens[:-1]]
    rows = torch.tensor([((a * current) ^ (b * previous)) % 17 for a, b in zip(tokens, previous_tokens)])
    table = p["engram.embed.weight"][rows].to(x.dtype)
    key, value = F.linear(table, p["engram.wkv.weight"].to(table.dtype)).split(
        [x.shape[1] * x.shape[2], x.shape[2]], dim=-1,
    )
    key = key.reshape_as(x).float()
    left = _rms(x.float(), p["engram.q_weight"], cfg["rms_norm_eps"])
    right = _rms(key, p["engram.k_weight"], cfg["rms_norm_eps"])
    score = (left * right).sum(-1) * x.shape[-1] ** -0.5
    gate = torch.where(score < 0, -1, 1) * score.abs().clamp_min(1e-6).sqrt()
    return (x.float() + gate.sigmoid()[..., None] * value.float()[:, None]).to(x.dtype), rows


def _source_kv(x, p, cfg, frequencies):
    blocks = list(x.split(2)[: len(x) // 2])
    values = [F.linear(block.float(), p["attn.compressor.wkv.weight"]) for block in blocks]
    scores = [F.linear(block.float(), p["attn.compressor.wgate.weight"]) for block in blocks]
    pooled = torch.stack([(value * score.softmax(0)).sum(0) for value, score in zip(values, scores)])
    latent = _rms(pooled.to(x.dtype), p["attn.compressor.norm.weight"], cfg["rms_norm_eps"])
    starts = torch.arange(0, len(blocks) * 2, 2)
    keys = _rms(F.linear(latent, p["attn.indexer.wk.weight"]), p["attn.indexer.k_norm.weight"], cfg["rms_norm_eps"])
    return _rotate(latent, frequencies, starts), _rotate(keys, frequencies, starts)


def _attention(x, p, cfg, layer, shared):
    compressed = cfg["compress_ratios"][layer] > 0
    freqs = _frequencies(cfg, compressed)
    positions = torch.arange(len(x))
    eps = cfg["rms_norm_eps"]
    qr = _rms(F.linear(x, p["attn.wq_a.weight"]), p["attn.q_norm.weight"], eps)
    q = F.linear(qr, p["attn.wq_b.weight"]).unflatten(-1, (-1, cfg["head_dim"]))
    q = _rotate(q, freqs, positions)
    window = _rms(F.linear(x, p["attn.wkv.weight"]), p["attn.kv_norm.weight"], eps)
    window = _rotate(window, freqs, positions)
    values = []
    for t in range(len(x)):
        rows = window[max(0, t + 1 - cfg["sliding_window"]): t + 1]
        if compressed:
            # This fixture's top-k covers every complete causal same-sample block.
            rows = torch.cat([rows, shared[:(t + 1) // 2]])
        scores = q[t].float() @ rows.float().T / math.sqrt(cfg["head_dim"])
        shift = scores.max(-1, keepdim=True).values
        numerator = (scores - shift).exp()
        divisor = numerator.sum(-1, keepdim=True) + (p["attn.attn_sink"][:, None] - shift).exp()
        values.append((numerator.to(rows.dtype).float() @ rows.float() / divisor).to(x.dtype))
    heads = _rotate(torch.stack(values), freqs, positions, inverse=True)
    group_dims = heads.flatten(1).unflatten(-1, (cfg["o_groups"], -1)).unbind(1)
    group_weights = p["attn.wo_a.weight"].unflatten(0, (cfg["o_groups"], -1)).unbind(0)
    return F.linear(torch.cat([F.linear(value, weight) for value, weight in zip(group_dims, group_weights)], -1),
                    p["attn.wo_b.weight"])


def _moe(x, p, cfg):
    scores = F.softplus(F.linear(x.float(), p["ffn.gate.weight"].float()) / cfg["gate_temp"]).sqrt()
    order = (scores + p["ffn.gate.bias"]).argsort(dim=-1, descending=True, stable=True)
    picked = order[:, :cfg["num_experts_per_tok"]]
    prob = scores.gather(-1, picked)
    prob = prob / (prob.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]

    def expert(value, prefix, scale):
        limit = cfg["swiglu_limit"]
        gate = F.linear(value, p[prefix + ".w1.weight"]).float().clamp(max=limit)
        up = F.linear(value, p[prefix + ".w3.weight"]).float().clamp(-limit, limit)
        return F.linear((F.silu(gate) * up * scale).to(x.dtype), p[prefix + ".w2.weight"])

    rows = []
    for token, value in enumerate(x):
        routed = [expert(value, f"ffn.experts.{int(idx)}", prob[token, slot]).float()
                  for slot, idx in enumerate(picked[token])]
        rows.append(sum(routed) + expert(value, "ffn.shared_experts", 1).float())
    return torch.stack(rows).to(x.dtype), picked, prob


def _sample(ids, w, cfg):
    stream = w["embed.weight"][ids][:, None].expand(-1, cfg["hc_mult"], -1)
    carry = torch.zeros(stream.shape[:-1])
    carry[:, 0] = 1
    traces = {}
    shared = None
    for layer in range(3):
        prefix = f"layers.{layer}."
        local = {name[len(prefix):]: value for name, value in w.items() if name.startswith(prefix)}
        if layer == 1:
            stream, traces["engram.rows"] = _engram(stream, ids, local, cfg, layer)
            traces["engram.output"] = stream
        attn_in = _rms(_collapse(stream, carry), local["attn_norm.weight"], cfg["rms_norm_eps"])
        traces[prefix + "attention_input"] = attn_in
        if layer == 1:
            shared, traces["shared.index_k"] = _source_kv(attn_in, local, cfg, _frequencies(cfg, True))
            traces["shared.kv"] = shared
        a_pre, a_post, a_carry = _mix(stream, "hc_attn", local, cfg)
        stream = _expand(_attention(attn_in, local, cfg, layer, shared), stream, a_post, a_carry)
        ffn_in = _rms(_collapse(stream, a_pre), local["ffn_norm.weight"], cfg["rms_norm_eps"])
        carry, f_post, f_carry = _mix(stream, "hc_ffn", local, cfg)
        output, picked, prob = _moe(ffn_in, local, cfg)
        stream = _expand(output, stream, f_post, f_carry)
        traces.update({prefix + "stream": stream, prefix + "pre_mix": carry,
                       prefix + "routed": picked, prefix + "probabilities": prob})
    hidden = _rms(_collapse(stream, carry), w["norm.weight"], cfg["rms_norm_eps"])
    return F.linear(hidden.float(), w["head.weight"].float()), traces


def main(input_path: Path, output_path: Path) -> None:
    torch.set_num_threads(1)
    data = torch.load(input_path, map_location="cpu", weights_only=True)
    w = {name: value.requires_grad_(name in data["trainable"]) for name, value in data["weights"].items()}
    cfg = data["config"]
    assert cfg["compress_ratios"] == [0, 2, 2] and cfg["index_topk"] >= 3
    assert cfg["scoring_func"] == "sqrtsoftplus" and cfg["norm_topk_prob"]
    assert (cfg["engram_vocab_size"], cfg["engram_max_ngram_size"], cfg["engram_n_heads"]) == (17, 2, 1)
    results = []
    for _ in range(2):
        projections = dict(w)
        for name in data["bf16_compute"]:
            projections[name] = w[name].bfloat16()
        samples = [_sample(ids, projections, cfg) for ids in data["samples"]]
        labels = [label[1:] for label in data["labels"]]
        loss = sum(F.cross_entropy(out[:-1], target, reduction="sum")
                   for (out, _), target in zip(samples, labels)) / sum(int((x != -100).sum()) for x in labels)
        loss.backward()
        gradients = {name: value.grad.clone() for name, value in w.items() if value.grad is not None}
        with torch.no_grad():
            for name, grad in gradients.items():
                w[name].add_(grad, alpha=-0.01)
                w[name].grad = None
        results.append({
            "loss": loss.detach(),
            "samples": [(out.detach(), {name: x.detach() for name, x in trace.items()}) for out, trace in samples],
            "gradients": gradients,
            "weights": {name: value.detach().clone() for name, value in w.items()},
        })
    torch.save(results, output_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
