"""DeepSeek V4.1 n-gram hashing, frozen host lookup and Engram projections."""

import hashlib
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...utils.flash_attn_utils import cu_seqlens_to_segment_ids

if TYPE_CHECKING:
    from .model import TurboDeepseekV41ForCausalLM
    from .packed_metadata import PackedAttentionMetadata


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def _find_next_prime(start: int, seen: set) -> int:
    candidate = start + 1
    while candidate in seen or not _is_prime(candidate):
        candidate += 1
    return candidate


def _build_engram_primes(
    num_layers: int,
    max_ngram_size: int,
    n_heads: int,
    engram_vocab_size: int,
) -> torch.Tensor:
    """Bucket modulus per (layer, n-gram size, head); primes are drawn in
    order from a global pool so bucket ranges never overlap."""
    seen: set = set()
    primes = []
    for _ in range(num_layers):
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes = []
            current = engram_vocab_size - 1
            for _ in range(n_heads):
                current = _find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        primes.append(per_ngram)
    # [num_layers, max_ngram_size - 1, n_heads]
    return torch.tensor(primes, dtype=torch.int64)


def _compute_engram_multipliers(
    layer_ids,
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """One odd multiplier per (layer, lookback); per-layer RNG so layers hash
    differently. Matches the reference (numpy PCG64, seed 10007 * layer)."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)  # [num_layers, max_ngram_size]


def build_compressed_token_map(tokenizer) -> tuple:
    """Map token ids onto the compressed id space where surface variants
    collapse together ("The"/"the"/"THE" hash identically).

    Ported from the reference implementation; the returned compressed vocab
    size is asserted against the config because a mismatch would silently
    rehash the whole engram table.
    """
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = tokenizer.backend_tokenizer
    key_to_new: dict = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def token_map_digest(token_map: list[int]) -> str:
    """Identify the ordered token mapping independently of path and host byte order."""
    return "v1:" + hashlib.sha256(np.asarray(token_map, dtype="<i8").tobytes()).hexdigest()


class NgramHashState(nn.Module):
    """Deterministic n-gram hash for the engram lookup (no parameters).

    Buffers are built lazily because tokenizer access is only possible once
    the model path is known (engine path passes it via ``build``; the HF
    reference path falls back to ``config._name_or_path``).
    """

    def __init__(self, top_config, text_config):
        super().__init__()
        self.layer_ids = tuple(text_config.engram_layer_ids)
        self.max_ngram_size = text_config.engram_max_ngram_size
        self.n_heads = text_config.engram_n_heads
        self.pad_token_id = text_config.engram_pad_token_id
        self.compressed_vocab_size = text_config.engram_compressed_vocab_size
        self.engram_vocab_size = text_config.engram_vocab_size
        self.vocab_size = text_config.vocab_size
        self._num_embeddings = list(text_config.engram_num_embeddings)
        self._top_config = top_config

        self.register_buffer("token_map", None, persistent=False)
        self.register_buffer("multipliers", None, persistent=False)
        self.register_buffer("primes", None, persistent=False)
        self.register_buffer("offsets", None, persistent=False)

    def build(self, device: torch.device, model_path: str | None = None) -> None:
        if self.token_map is not None:
            return
        from transformers import AutoTokenizer

        path = model_path or self._top_config._name_or_path
        if not path:
            raise RuntimeError(
                "NgramHashState needs a tokenizer path: pass model_path to "
                "build() or set config._name_or_path."
            )
        tokenizer = AutoTokenizer.from_pretrained(path)
        token_map, compressed_vocab_size = build_compressed_token_map(tokenizer)
        if compressed_vocab_size != self.compressed_vocab_size:
            raise RuntimeError(
                f"engram compressed vocab size mismatch: tokenizer gives "
                f"{compressed_vocab_size}, config expects "
                f"{self.compressed_vocab_size} - the table would be silently "
                f"rehashed. Check the tokenizer against the checkpoint."
            )

        self._top_config.text_config.engram_token_map_digest = token_map_digest(token_map)

        # Layout validation (FSDPTurbo reference): layer ids must be unique
        # and the tables must cover every prime bucket range.
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("engram layer ids must be unique.")

        primes = _build_engram_primes(
            len(self.layer_ids), self.max_ngram_size, self.n_heads, self.engram_vocab_size
        )
        # Buckets are contiguous within each layer, in (n-gram, head) order.
        sizes = primes.flatten(1)
        ends = sizes.cumsum(dim=1)
        if (ends[:, -1] > primes.new_tensor(self._num_embeddings)).any():
            raise ValueError("engram table rows do not cover the generated hash bucket ranges.")
        multipliers = _compute_engram_multipliers(
            self.layer_ids, self.max_ngram_size, compressed_vocab_size
        )

        self.token_map = torch.tensor(token_map, dtype=torch.int64).to(device)
        self.multipliers = multipliers.to(device)
        self.primes = primes.to(device)
        self.offsets = (ends - sizes).to(device)

    def hash_shard(
        self, input_ids: torch.Tensor, metadata: "PackedAttentionMetadata", rows: slice, *, on_cpu: bool = False,
    ) -> torch.Tensor:
        """Hash the local rows with just enough left context for the longest n-gram."""
        start = max(0, rows.start - (self.max_ngram_size - 1))
        tokens = input_ids[:, start:rows.stop]
        segments = metadata.segment_ids[:, start:rows.stop]
        if on_cpu:
            tokens = tokens.cpu()
            if metadata.cu_seqlens is None:
                segments = segments.cpu()
            else:
                # Keep the final boundary before the SP alignment tail.
                cu = metadata.layout_source.cpu_cu_seqlens
                local_cu = (cu - start).clamp(0, tokens.size(1))
                segments = cu_seqlens_to_segment_ids(local_cu, tokens.size(1))
        return self(tokens, segments)[:, rows.start - start:]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """hash ids [b, s, n_engram_layers, n_hash_cols]."""
        if self.token_map is None:
            self.build(input_ids.device)

        bsz, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]  # [b, s]
        pad_id = self.token_map[self.pad_token_id]
        seq = attention_mask

        positions = torch.arange(seqlen, device=input_ids.device)
        blocked = torch.zeros(bsz, seqlen, dtype=torch.bool, device=input_ids.device)
        tokens = []
        for shift in range(self.max_ngram_size):
            src_pos = (positions - shift).clamp_min(0)
            source = compressed.gather(1, src_pos.unsqueeze(0).expand(bsz, -1))
            src_seq = seq.gather(1, src_pos.unsqueeze(0).expand(bsz, -1))
            # An n-gram never crosses a segment boundary or touches padding.
            blocked = blocked | (positions - shift < 0) | (src_seq != seq) | (src_seq == 0) | (seq == 0)
            tokens.append(torch.where(blocked, pad_id, source))
        tokens = torch.stack(tokens, dim=-1)  # [b, s, max_ngram_size]

        # XOR the multiplied ids one lookback at a time; each running value
        # is the hash of an (i+1)-gram landing in its own prime bucket.
        products = tokens.unsqueeze(2) * self.multipliers  # [b, s, L, n]
        rolling = products[..., 0]
        hashes = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        hash_cols = torch.cat(hashes, dim=-1)  # [b, s, L, (n-1)*H]
        return hash_cols + self.offsets


class EngramRows(NamedTuple):
    """Frozen host embeddings for one layer on the local sequence shard."""

    memory: torch.Tensor


def prefetch_host_engram(
    model: "TurboDeepseekV41ForCausalLM",
    input_ids: torch.Tensor,
    metadata: "PackedAttentionMetadata",
    rows: slice,
) -> tuple[EngramRows, ...]:
    """Gather frozen rows once before the checkpointed decoder layers."""
    hasher = model.engram_hash
    hashes = hasher.hash_shard(input_ids, metadata, rows, on_cpu=True)
    return tuple(
        EngramRows(model.layers[layer_id].engram.embed(ids).flatten(-2).to(input_ids.device))
        for layer_id, ids in zip(hasher.layer_ids, hashes.unbind(dim=2), strict=True)
    )


class DeepseekV41Engram(nn.Module):
    """Gated n-gram lookup with a frozen table and trainable projections."""

    def __init__(self, text_config, layer_hash_index: int):
        super().__init__()
        self.dim = text_config.hidden_size
        self.hc_mult = text_config.hc_mult
        self.clamp_value = 1e-6
        self.eps = text_config.rms_norm_eps

        num_rows = text_config.engram_num_embeddings[layer_hash_index]
        n_hash_cols = (text_config.engram_max_ngram_size - 1) * text_config.engram_n_heads
        self.embed = nn.Embedding(num_rows, text_config.engram_head_dim)
        self.wkv = nn.Linear(
            n_hash_cols * text_config.engram_head_dim,
            text_config.hidden_size * (text_config.hc_mult + 1),
            bias=False,
        )
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim))

    def forward(self, x: torch.Tensor, inputs: torch.Tensor | EngramRows) -> torch.Tensor:
        if isinstance(inputs, EngramRows):
            memory = inputs.memory
        else:
            memory = self.embed(inputs).flatten(-2)
        memory = memory.to(x.dtype)
        # Host offload keeps FP32 master parameters. Match the inference
        # GEMM dtype instead of using the NPU's mixed BF16/FP32 linear path.
        kv = F.linear(memory, self.wkv.weight.to(memory.dtype))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        h = x.float()
        # Normalized per (token, hc copy) over dim, NOT jointly over copies.
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(
            key.square().mean(-1) + self.eps
        )
        dot = (h * weight * key).sum(-1) * rstd * self.dim ** -0.5
        # Signed sqrt before the sigmoid, matching the training kernel; the
        # where-form avoids copysign (NPU portability, FSDPTurbo reference).
        magnitude = dot.abs().clamp_min(self.clamp_value).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)

    def init_weights(self, _init_std: float):
        nn.init.trunc_normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.wkv.weight, mean=0.0, std=0.02)
        nn.init.ones_(self.q_weight)
        nn.init.ones_(self.k_weight)
