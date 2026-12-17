#!/usr/bin/env python3
"""Verify Ling-3.0-tiny template masking and CUDA TorchTurbo vs upstream FSDP2 alignment.

Two modes are supported:
  1. ``--check-template-only`` (CPU): checks config/weight-index compatibility,
     ``ling_v3`` formatting parity with ``chat_template.jinja``, label masking,
     and ms-swift packed boundary normalization on real ``science.jsonl`` rows.
  2. Full distributed CUDA alignment (launch with ``torchrun --nproc_per_node=N``):
     runs deterministic BF16 forward+backward comparisons between TorchTurbo
     FSDP2 and an upstream non-TorchTurbo PyTorch FSDP2 model loaded from the
     same weights across three complementary views:
       a. Full 24-layer end-to-end free routing (with per-layer MoE routing-flip
          attribution),
       b. Full 24-layer end-to-end with TorchTurbo MoE routers pinned to the
          upstream top-k expert indices, and
       c. Isolated single-layer forward+backward on representative layers
          (L0 KDA+Dense, L1 KDA+MoE, L3 MLA+MoE) given identical layer inputs
          and output gradients.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MethodType
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
)
from torch.distributed.tensor import DTensor

EPS = 1e-8
DEFAULT_TT_CONFIG = Path(__file__).resolve().with_name("sft_cuda.yaml")
ISOLATED_LAYERS: tuple[tuple[int, str], ...] = (
    (0, "KDA+Dense"),
    (1, "KDA+MoE"),
    (3, "MLA+MoE"),
)
EXPECTED_MLA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)

_IGNORE_INDEX = -100
_EXPERT_PROJECTIONS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
_ALIGNMENT_OPS: tuple[str, ...] = (
    "causal_conv1d",
    "kda",
    "cross_entropy_loss",
    "swiglu",
    "rms_norm",
    "grouped_matmul",
    "moe_permutation",
    "moe_unpermutation",
)
_LAYER_WEIGHT_PATTERN = re.compile(r"^model\.layers\.(\d+)\.")
_MLA_WEIGHT_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn|attention)\.(?:kv_a_proj_with_mqa|kv_b_proj)\."
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CUDA alignment command-line arguments.

    Args:
        argv: Optional argument sequence excluding the executable name.

    Returns:
        Validated argument namespace.

    Raises:
        SystemExit: If any argument is invalid.
    """
    parser = argparse.ArgumentParser(
        description="Verify Ling-3.0-tiny template masking and CUDA alignment."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Local path to Ling-3.0-tiny weights.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to science.jsonl or ShareGPT JSON dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs/ling_tiny_alignment",
        help="Directory for alignment JSON/Markdown reports.",
    )
    parser.add_argument(
        "--tt-config",
        default=str(DEFAULT_TT_CONFIG),
        help="TorchTurbo CUDA training YAML configuration.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=1024,
        help="Max token length for alignment sample.",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=128,
        help="Min token length for automatic alignment sample selection.",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=None,
        help="Explicit 0-based record index in dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed.",
    )
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=1024,
        help="TorchTurbo loss chunk size.",
    )
    parser.add_argument(
        "--no-loss-chunk",
        action="store_true",
        help="Disable chunked LM loss on TorchTurbo path.",
    )
    parser.add_argument(
        "--ep-size",
        type=int,
        default=1,
        help="Expert parallel size for TorchTurbo path (only 1 is supported).",
    )
    parser.add_argument(
        "--cpu-offload",
        choices=("none", "full"),
        default="none",
        help="FSDP2 CPU offload mode during alignment.",
    )
    parser.add_argument(
        "--check-template-only",
        action="store_true",
        help="Run CPU-only config, weight-index, template, masking, and packing checks.",
    )
    args = parser.parse_args(argv)

    if args.seq_len <= 0:
        parser.error("--seq-len must be positive.")
    if not (0 <= args.min_len <= args.seq_len):
        parser.error("--min-len must satisfy 0 <= --min-len <= --seq-len.")
    if args.sample_index is not None and args.sample_index < 0:
        parser.error("--sample-index must be non-negative.")
    if not args.no_loss_chunk and args.loss_chunk_size <= 0:
        parser.error("--loss-chunk-size must be positive when loss chunking is enabled.")
    if args.ep_size != 1:
        parser.error("Expert-gradient alignment currently supports --ep-size 1 only.")

    return args


def _sharegpt_row_to_messages(
    row: dict[str, Any],
    *,
    row_index: int,
) -> list[dict[str, str]]:
    """Normalize a ShareGPT or messages dataset row into chat messages.

    Args:
        row: Parsed JSON object for one dataset record.
        row_index: Zero-based dataset record index for error messages.

    Returns:
        Normalized list of ``{"role": ..., "content": ...}`` dicts.

    Raises:
        ValueError: If the record schema, roles, or content types are invalid.
    """
    if not isinstance(row, dict):
        raise ValueError(f"Dataset row {row_index} must be a JSON object.")

    role_map = {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "system": "system",
    }
    raw_turns = row.get("conversations")
    if raw_turns is None:
        raw_turns = row.get("messages")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError(
            f"Dataset row {row_index} must contain a non-empty conversation list."
        )

    messages: list[dict[str, str]] = []
    for turn_index, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            raise ValueError(
                f"Dataset row {row_index}, turn {turn_index} must be a JSON object."
            )
        raw_role = turn.get("from", turn.get("role"))
        if not isinstance(raw_role, str):
            raise ValueError(
                f"Dataset row {row_index}, turn {turn_index} has invalid role {raw_role!r}."
            )
        role = role_map.get(raw_role.strip().lower())
        if role is None:
            raise ValueError(
                f"Dataset row {row_index}, turn {turn_index} has unknown role {raw_role!r}."
            )
        content = turn.get("value", turn.get("content"))
        if not isinstance(content, str):
            raise ValueError(
                f"Dataset row {row_index}, turn {turn_index} requires string content, "
                f"got {type(content).__name__}."
            )
        messages.append({"role": role, "content": content})

    system_prompt = row.get("system")
    if system_prompt is not None and messages[0]["role"] != "system":
        if not isinstance(system_prompt, str):
            raise ValueError(
                f"Dataset row {row_index} requires string system prompt, "
                f"got {type(system_prompt).__name__}."
            )
        if system_prompt.strip():
            messages.insert(0, {"role": "system", "content": system_prompt})

    return messages


def _iter_dataset_rows(
    dataset_path: str,
    *,
    sample_index: int | None,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Iterate indexed records from a JSONL file or JSON array file.

    Blank JSONL lines do not consume dataset record indices.

    Args:
        dataset_path: Path to the dataset file.
        sample_index: Optional 0-based record index to fetch exclusively.

    Yields:
        Tuples of ``(record_index, row_dict)``.

    Raises:
        IndexError: If ``sample_index`` is outside the dataset bounds.
        ValueError: If the dataset JSON is malformed.
    """
    path = Path(dataset_path)
    with path.open("r", encoding="utf-8-sig") as handle:
        first_nonempty = next((line for line in handle if line.strip()), "")
        handle.seek(0)

        if first_nonempty.lstrip().startswith("["):
            rows = json.load(handle)
            if not isinstance(rows, list):
                raise ValueError(f"Expected a JSON array in {path}.")
            if sample_index is not None:
                if not 0 <= sample_index < len(rows):
                    raise IndexError(
                        f"Sample index {sample_index} is out of range for {len(rows)} rows."
                    )
                yield sample_index, rows[sample_index]
                return
            yield from enumerate(rows)
            return

        num_rows = 0
        for line in handle:
            if not line.strip():
                continue
            row_idx = num_rows
            num_rows += 1
            if sample_index is not None and row_idx != sample_index:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if sample_index is not None:
                    raise ValueError(f"Invalid JSON at dataset row {row_idx}.") from exc
                continue
            yield row_idx, row
            if sample_index is not None:
                return

        if sample_index is not None:
            raise IndexError(
                f"Sample index {sample_index} is out of range for {num_rows} rows."
            )


def _build_ling_v3_template(model_path: str, max_length: int) -> tuple[Any, Any]:
    """Build TorchTurbo's registered ms-swift ``ling_v3`` template."""
    from swift.model.model_meta import ModelInfo, ModelMeta
    from transformers import AutoTokenizer

    from torchturbo.models.bailing_hybrid.swift_template import (
        LingV3Template,
        _make_ling_v3_template_meta,
        _register_ling_v3_agent_template,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    tokenizer.model_info = ModelInfo(
        model_type="turbo_bailing_hybrid",
        model_dir=model_path,
        torch_dtype=torch.bfloat16,
        max_model_len=max_length,
        quant_method=None,
        quant_bits=None,
        task_type="causal_lm",
    )
    tokenizer.model_meta = ModelMeta(
        model_type="turbo_bailing_hybrid",
        model_groups=[],
        is_multimodal=False,
    )
    _register_ling_v3_agent_template()
    template = LingV3Template(
        tokenizer,
        _make_ling_v3_template_meta("ling_v3", LingV3Template),
        max_length=max_length,
        loss_scale="ignore_empty_think",
        add_non_thinking_prefix=True,
    )
    template.set_mode("train")
    return tokenizer, template


def _encode_messages(
    template: Any,
    messages: list[dict[str, str]],
) -> dict[str, list[int]]:
    """Encode messages with ``ling_v3`` and fold zero loss scales into ``-100`` labels."""
    encoded = template.encode(
        {"messages": [msg.copy() for msg in messages]},
        return_length=True,
    )
    input_ids = [int(tok) for tok in encoded["input_ids"]]
    labels = [int(tok) for tok in encoded["labels"]]
    if len(input_ids) != len(labels):
        raise ValueError(
            f"Encoded input_ids ({len(input_ids)}) and labels ({len(labels)}) differ in length."
        )

    loss_scale = encoded.get("loss_scale")
    if loss_scale is not None:
        if len(loss_scale) != len(labels):
            raise ValueError(
                f"Encoded loss_scale ({len(loss_scale)}) and labels ({len(labels)}) differ in length."
            )
        masked_labels: list[int] = []
        for idx, (lbl, scale) in enumerate(zip(labels, loss_scale, strict=True)):
            scale_val = float(scale)
            if not math.isfinite(scale_val):
                raise ValueError(f"Non-finite loss_scale at token index {idx}: {scale!r}.")
            masked_labels.append(_IGNORE_INDEX if (lbl == _IGNORE_INDEX or scale_val == 0.0) else lbl)
        labels = masked_labels

    return {"input_ids": input_ids, "labels": labels}


def _turn_masking_ok(
    tokenizer: Any,
    encoded: dict[str, list[int]],
    messages: list[dict[str, str]],
    *,
    require_empty_think: bool = False,
) -> bool:
    """Verify prompt masking and contiguous assistant supervision for alternating turns."""
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    if not messages or len(messages) % 2 != 0 or len(input_ids) != len(labels):
        return False

    num_tokens = len(input_ids)
    cursor = 0
    for turn_idx in range(0, len(messages), 2):
        user = messages[turn_idx]
        assistant = messages[turn_idx + 1]
        if user["role"] != "user" or assistant["role"] != "assistant":
            return False

        prompt_start = cursor
        while cursor < num_tokens and labels[cursor] == _IGNORE_INDEX:
            cursor += 1
        if cursor == prompt_start or cursor == num_tokens:
            return False

        prompt_text = tokenizer.decode(input_ids[prompt_start:cursor], skip_special_tokens=False)
        user_pos = prompt_text.find(user["content"])
        if user_pos < 0:
            return False
        if require_empty_think and "<think></think>" not in prompt_text[user_pos + len(user["content"]) :]:
            return False

        assistant_start = cursor
        while cursor < num_tokens and labels[cursor] != _IGNORE_INDEX:
            if labels[cursor] != input_ids[cursor]:
                return False
            cursor += 1
        if cursor == assistant_start:
            return False

        supervised_text = tokenizer.decode(labels[assistant_start:cursor], skip_special_tokens=False)
        if supervised_text != assistant["content"] + "<|role_end|>":
            return False

    return all(lbl == _IGNORE_INDEX for lbl in labels[cursor:])


def _audit_packed_boundary(
    first_encoded: dict[str, list[int]],
    second_encoded: dict[str, list[int]],
) -> dict[str, Any]:
    """Exercise TorchTurbo's ms-swift ``bridge_packed_inputs`` on two encoded sequences."""
    from torchturbo.adapters.msswift.inputs_bridging import bridge_packed_inputs

    samples = (first_encoded, second_encoded)
    sequence_lengths = [len(sample["input_ids"]) for sample in samples]
    len_a, len_b = sequence_lengths
    if len_a <= 0 or len_b <= 0:
        raise ValueError("Packed boundary audit requires two non-empty sequences.")

    packed_inputs: dict[str, Any] = {
        "input_ids": torch.tensor(
            [[tok for s in samples for tok in s["input_ids"]]],
            dtype=torch.long,
            device="cpu",
        ),
        "labels": torch.tensor(
            [[tok for s in samples for tok in s["labels"]]],
            dtype=torch.long,
            device="cpu",
        ),
        "position_ids": torch.tensor(
            [[pos for length in sequence_lengths for pos in range(length)]],
            dtype=torch.long,
            device="cpu",
        ),
    }
    bridged = bridge_packed_inputs(packed_inputs, sequence_lengths=sequence_lengths)

    cu_q = bridged["cu_seq_lens_q"].tolist()
    cu_k = bridged["cu_seq_lens_k"].tolist()
    max_q = int(bridged["max_length_q"])
    max_k = int(bridged["max_length_k"])
    pos_ids = bridged["position_ids"]
    labels = bridged["labels"]
    expected_shape = (1, len_a + len_b)

    boundary_ok = (
        cu_q == [0, len_a, len_a + len_b]
        and cu_k == [0, len_a, len_a + len_b]
        and max_q == max(len_a, len_b)
        and max_k == max(len_a, len_b)
        and tuple(pos_ids.shape) == expected_shape
        and tuple(labels.shape) == expected_shape
        and int(pos_ids[0, 0].item()) == 0
        and int(pos_ids[0, len_a].item()) == 0
        and int(labels[0, 0].item()) == _IGNORE_INDEX
        and int(labels[0, len_a].item()) == _IGNORE_INDEX
    )
    return {
        "packed_sequence_lengths": sequence_lengths,
        "packed_cu_seqlens": cu_q,
        "packed_max_length_q": max_q,
        "packed_boundary_check_ok": boundary_ok,
    }


def _audit_template_and_packing(tokenizer: Any, template: Any) -> dict[str, Any]:
    """Audit thinking, non-thinking, multi-turn masking, and packed boundaries."""
    clean_think_messages = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "<think>2 plus 2 equals 4.</think>4"},
    ]
    non_think_messages = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]
    multi_turn_messages = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "What is 3 + 3?"},
        {"role": "assistant", "content": "6"},
    ]

    clean_think_encoded = _encode_messages(template, clean_think_messages)
    non_think_encoded = _encode_messages(template, non_think_messages)
    multi_turn_encoded = _encode_messages(template, multi_turn_messages)

    ct_decoded = tokenizer.decode(clean_think_encoded["input_ids"], skip_special_tokens=False)
    ct_expected = tokenizer.apply_chat_template(
        clean_think_messages,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=False,
    )

    nt_decoded = tokenizer.decode(non_think_encoded["input_ids"], skip_special_tokens=False)
    nt_expected = tokenizer.apply_chat_template(
        non_think_messages,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=False,
    )
    nt_target = tokenizer.decode(
        [tok for tok in non_think_encoded["labels"] if tok != _IGNORE_INDEX],
        skip_special_tokens=False,
    )

    packing_audit = _audit_packed_boundary(clean_think_encoded, non_think_encoded)
    return {
        "clean_thinking_exact_jinja_match": ct_decoded == ct_expected,
        "clean_thinking_masking_ok": _turn_masking_ok(
            tokenizer, clean_think_encoded, clean_think_messages
        ),
        "non_thinking_exact_jinja_match": nt_decoded == nt_expected,
        "non_thinking_has_empty_think_in_input": "<think></think>" in nt_decoded,
        "non_thinking_empty_think_masked": (
            _turn_masking_ok(
                tokenizer,
                non_think_encoded,
                non_think_messages,
                require_empty_think=True,
            )
            and nt_target == "4<|role_end|>"
        ),
        "non_thinking_supervised_text": nt_target,
        "multi_turn_masking_ok": _turn_masking_ok(
            tokenizer,
            multi_turn_encoded,
            multi_turn_messages,
            require_empty_think=True,
        ),
        **packing_audit,
    }


def select_fixed_batch(
    model_path: str,
    dataset_path: str,
    *,
    seq_len: int,
    min_len: int,
    sample_index: int | None,
) -> dict[str, Any]:
    """Select and encode a reproducible dataset row and audit template/packing behavior.

    Args:
        model_path: Local Ling-3.0-tiny checkpoint directory.
        dataset_path: Path to ShareGPT JSON or JSONL dataset.
        seq_len: Maximum allowed sequence length.
        min_len: Minimum sequence length for automatic sample selection.
        sample_index: Optional explicit 0-based record index.

    Returns:
        Dictionary containing ``input_ids``, ``labels``, ``sample_sha256``,
        token counts, and template/packing audit results.

    Raises:
        IndexError: If ``sample_index`` is out of dataset bounds.
        ValueError: If selection arguments or an explicit sample are invalid.
        RuntimeError: If automatic selection finds no qualifying sample.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    if not (0 <= min_len <= seq_len):
        raise ValueError("min_len must satisfy 0 <= min_len <= seq_len.")
    if sample_index is not None and sample_index < 0:
        raise ValueError("sample_index must be non-negative.")

    tokenizer, template = _build_ling_v3_template(model_path, max_length=seq_len)

    chosen_idx: int | None = None
    chosen_messages: list[dict[str, str]] | None = None
    chosen_encoded: dict[str, list[int]] | None = None
    num_encoding_failures = 0
    last_error: Exception | None = None

    for idx, row in _iter_dataset_rows(dataset_path, sample_index=sample_index):
        if sample_index is not None:
            messages = _sharegpt_row_to_messages(row, row_index=idx)
            if len(messages) < 2 or messages[-1]["role"] != "assistant":
                raise ValueError(
                    f"Sample index {idx} must have >= 2 messages ending with an assistant turn."
                )
            encoded = _encode_messages(template, messages)
        else:
            try:
                messages = _sharegpt_row_to_messages(row, row_index=idx)
                if len(messages) < 2 or messages[-1]["role"] != "assistant":
                    continue
                encoded = _encode_messages(template, messages)
            except Exception as exc:
                num_encoding_failures += 1
                last_error = exc
                continue

        num_tokens = len(encoded["input_ids"])
        num_supervised_next = sum(1 for tok in encoded["labels"][1:] if tok != _IGNORE_INDEX)
        if sample_index is not None:
            if num_tokens > seq_len:
                raise ValueError(
                    f"Sample index {idx} has {num_tokens} tokens, exceeding seq_len={seq_len}."
                )
            if num_supervised_next <= 0:
                raise ValueError(
                    f"Sample index {idx} has no supervised next-token targets."
                )
            chosen_idx = idx
            chosen_messages = messages
            chosen_encoded = encoded
            break

        if min_len <= num_tokens <= seq_len and num_supervised_next > 16:
            chosen_idx = idx
            chosen_messages = messages
            chosen_encoded = encoded
            break

    if chosen_encoded is None or chosen_messages is None or chosen_idx is None:
        raise RuntimeError(
            f"No suitable sample found in {dataset_path} within [{min_len}, {seq_len}] tokens "
            f"(encoding failures={num_encoding_failures})."
        ) from last_error

    input_ids = chosen_encoded["input_ids"]
    labels = chosen_encoded["labels"]
    supervised_tokens = [tok for tok in labels if tok != _IGNORE_INDEX]
    num_supervised_next_tokens = sum(1 for tok in labels[1:] if tok != _IGNORE_INDEX)
    num_masked_tokens = len(labels) - len(supervised_tokens)

    canonical_bytes = json.dumps(
        {"input_ids": input_ids, "labels": labels},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    sample_sha256 = hashlib.sha256(canonical_bytes).hexdigest()

    decoded_full = tokenizer.decode(input_ids, skip_special_tokens=False)
    expected_jinja = tokenizer.apply_chat_template(
        chosen_messages,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=False,
    )
    first_diff_idx = next(
        (i for i, (a, b) in enumerate(zip(decoded_full, expected_jinja)) if a != b),
        min(len(decoded_full), len(expected_jinja))
        if len(decoded_full) != len(expected_jinja)
        else None,
    )
    jinja_diff_context = None
    if first_diff_idx is not None:
        lo = max(0, first_diff_idx - 40)
        hi = first_diff_idx + 80
        jinja_diff_context = {
            "first_diff_index": first_diff_idx,
            "ling_v3_slice": decoded_full[lo:hi],
            "jinja_slice": expected_jinja[lo:hi],
        }

    template_audit = _audit_template_and_packing(tokenizer, template)
    return {
        "sample_index": chosen_idx,
        "sample_sha256": sample_sha256,
        "seq_len": len(input_ids),
        "num_tokens": len(input_ids),
        "supervised_tokens": len(supervised_tokens),
        "num_supervised_tokens": len(supervised_tokens),
        "num_supervised_next_tokens": num_supervised_next_tokens,
        "num_masked_tokens": num_masked_tokens,
        "num_encoding_failures": num_encoding_failures,
        "exact_jinja_match": decoded_full == expected_jinja,
        "exact_jinja_match_after_post_think_newline_norm": (
            decoded_full == expected_jinja
            or decoded_full.replace("</think>\n", "</think>") == expected_jinja
        ),
        "jinja_diff_context": jinja_diff_context,
        "decoded_full_preview": decoded_full[:240],
        "decoded_supervised_preview": tokenizer.decode(
            supervised_tokens[:64], skip_special_tokens=False
        ),
        **template_audit,
        "input_ids": input_ids,
        "labels": labels,
    }


def check_config_and_weights(model_path: str) -> dict[str, Any]:
    """Inspect Ling-3.0-tiny ``config.json`` and safetensors index metadata.

    Args:
        model_path: Local checkpoint directory.

    Returns:
        Architecture, expert routing, MTP, and shard-integrity metadata.

    Raises:
        FileNotFoundError: If required config or index files are absent.
        ValueError: If the checkpoint metadata or MLA layer layout is invalid.
    """
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config

    model_dir = Path(model_path)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected a JSON object in {model_dir / 'config.json'}.")

    cfg = BailingMoeV3Config.from_pretrained(model_path, local_files_only=True)
    index_path = model_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index_data, dict):
        raise ValueError(f"Expected a JSON object in {index_path}.")

    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Missing or empty weight_map in {index_path}.")

    shard_files = sorted(set(weight_map.values()))
    missing_shard_files = [
        shard for shard in shard_files if not (model_dir / shard).is_file()
    ]

    num_layers = int(cfg.num_hidden_layers)
    mla_layers = [
        i
        for i in range(num_layers)
        if (i + 1) % cfg.layer_group_size == 0
        or i >= num_layers // cfg.layer_group_size * cfg.layer_group_size
    ]
    weight_mla_layers = sorted(
        {
            int(match.group(1))
            for key in weight_map
            if (match := _MLA_WEIGHT_PATTERN.match(key)) is not None
            and int(match.group(1)) < num_layers
        }
    )
    if weight_mla_layers and weight_mla_layers != mla_layers:
        raise ValueError(
            f"Config MLA layer layout {mla_layers} disagrees with safetensors MLA keys "
            f"{weight_mla_layers}."
        )

    kda_layers = [i for i in range(num_layers) if i not in mla_layers]
    mtp_keys = [
        key
        for key in weight_map
        if (match := _LAYER_WEIGHT_PATTERN.match(key)) is not None
        and int(match.group(1)) >= num_layers
    ]

    return {
        "model_type": cfg.model_type,
        "architectures": raw_cfg.get("architectures"),
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": num_layers,
        "layer_group_size": cfg.layer_group_size,
        "num_mla_layers": len(mla_layers),
        "mla_layer_indices": mla_layers,
        "num_kda_layers": len(kda_layers),
        "first_k_dense_replace": cfg.first_k_dense_replace,
        "num_experts": cfg.num_experts,
        "num_shared_experts": cfg.num_shared_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "n_group": cfg.n_group,
        "topk_group": cfg.topk_group,
        "q_lora_rank": cfg.q_lora_rank,
        "kv_lora_rank": cfg.kv_lora_rank,
        "no_kda_lora": cfg.no_kda_lora,
        "kda_safe_gate": cfg.kda_safe_gate,
        "kda_lower_bound": cfg.kda_lower_bound,
        "num_nextn_predict_layers": cfg.num_nextn_predict_layers,
        "mtp_loss_scaling_factor": cfg.mtp_loss_scaling_factor,
        "num_weight_keys": len(weight_map),
        "num_weight_shards": len(shard_files),
        "num_mtp_weight_keys": len(mtp_keys),
        "missing_shard_files": missing_shard_files,
    }


def validate_preflight(
    cfg_report: dict[str, Any],
    batch_report: dict[str, Any],
) -> None:
    """Enforce Ling-3.0-tiny checkpoint, template, masking, and packing invariants.

    Args:
        cfg_report: Output from ``check_config_and_weights``.
        batch_report: Output from ``select_fixed_batch``.

    Raises:
        ValueError: If any preflight invariant fails.
    """
    expected_cfg = {
        "num_hidden_layers": 24,
        "num_kda_layers": 18,
        "first_k_dense_replace": 1,
        "num_experts": 128,
        "num_shared_experts": 1,
        "num_experts_per_tok": 8,
        "num_nextn_predict_layers": 0,
        "num_mtp_weight_keys": 0,
    }
    for key, expected in expected_cfg.items():
        actual = cfg_report.get(key)
        if actual != expected or isinstance(actual, bool):
            raise ValueError(
                f"Config preflight failed for {key}: expected {expected!r}, got {actual!r}."
            )

    mla_indices = cfg_report.get("mla_layer_indices")
    if not isinstance(mla_indices, (list, tuple)) or tuple(mla_indices) != EXPECTED_MLA_LAYERS:
        raise ValueError(
            f"Config preflight failed for mla_layer_indices: expected {list(EXPECTED_MLA_LAYERS)}, "
            f"got {mla_indices!r}."
        )

    missing_shards = cfg_report.get("missing_shard_files")
    if not isinstance(missing_shards, list) or missing_shards:
        raise ValueError(
            f"Checkpoint preflight found missing safetensors shards: {missing_shards!r}."
        )

    required_checks = (
        "clean_thinking_exact_jinja_match",
        "clean_thinking_masking_ok",
        "non_thinking_exact_jinja_match",
        "non_thinking_empty_think_masked",
        "multi_turn_masking_ok",
        "packed_boundary_check_ok",
        "exact_jinja_match_after_post_think_newline_norm",
    )
    for key in required_checks:
        if batch_report.get(key) is not True:
            raise ValueError(
                f"Template/packing preflight failed for {key}: got {batch_report.get(key)!r}."
            )

    num_supervised_next = batch_report.get("num_supervised_next_tokens")
    if type(num_supervised_next) is not int or num_supervised_next <= 0:
        raise ValueError(
            f"Batch preflight requires positive num_supervised_next_tokens, got {num_supervised_next!r}."
        )


def _selected_target_names(
    layer_kda: int = 0,
    layer_moe: int = 1,
    layer_mla: int = 3,
) -> set[str]:
    """Return representative parameter FQNs spanning all Ling-3.0-tiny component families."""
    return {
        "model.word_embeddings.weight",
        f"model.layers.{layer_kda}.input_layernorm.weight",
        f"model.layers.{layer_kda}.attention.q_proj.weight",
        f"model.layers.{layer_kda}.attention.k_proj.weight",
        f"model.layers.{layer_kda}.attention.v_proj.weight",
        f"model.layers.{layer_kda}.attention.q_conv1d.weight",
        f"model.layers.{layer_kda}.attention.f_proj.weight",
        f"model.layers.{layer_kda}.attention.b_proj.weight",
        f"model.layers.{layer_kda}.attention.A_log",
        f"model.layers.{layer_kda}.attention.dt_bias",
        f"model.layers.{layer_kda}.attention.g_proj.weight",
        f"model.layers.{layer_kda}.attention.o_norm.weight",
        f"model.layers.{layer_kda}.attention.o_proj.weight",
        f"model.layers.{layer_kda}.mlp.gate_proj.weight",
        f"model.layers.{layer_kda}.mlp.up_proj.weight",
        f"model.layers.{layer_kda}.mlp.down_proj.weight",
        f"model.layers.{layer_moe}.mlp.gate.weight",
        f"model.layers.{layer_moe}.mlp.shared_experts.gate_proj.weight",
        f"model.layers.{layer_moe}.mlp.shared_experts.up_proj.weight",
        f"model.layers.{layer_moe}.mlp.shared_experts.down_proj.weight",
        f"model.layers.{layer_mla}.attention.q_a_proj.weight",
        f"model.layers.{layer_mla}.attention.q_a_layernorm.weight",
        f"model.layers.{layer_mla}.attention.q_b_proj.weight",
        f"model.layers.{layer_mla}.attention.kv_a_proj_with_mqa.weight",
        f"model.layers.{layer_mla}.attention.kv_a_layernorm.weight",
        f"model.layers.{layer_mla}.attention.kv_b_proj.weight",
        f"model.layers.{layer_mla}.attention.g_proj.weight",
        f"model.layers.{layer_mla}.attention.dense.weight",
        "model.norm.weight",
        "lm_head.weight",
    }


def _expected_e2e_names(moe_layer_idx: int = 1) -> set[str]:
    """Return the complete expected E2E gradient coverage including stacked MoE experts."""
    names = _selected_target_names(layer_moe=moe_layer_idx)
    prefix = f"model.layers.{moe_layer_idx}.mlp.experts."
    names.update(f"{prefix}all_{proj}.weight" for proj in _EXPERT_PROJECTIONS)
    return names


def _verify_grad_presence_across_ranks(
    named_params: list[tuple[str, torch.nn.Parameter]],
    device: torch.device,
) -> list[bool]:
    """Verify every distributed rank agrees on ``param.grad is not None`` before collectives.

    Args:
        named_params: Deterministically ordered ``(name, parameter)`` pairs.
        device: CUDA device used for the MIN/MAX collective check.

    Returns:
        Presence boolean per parameter matching ``named_params`` order.

    Raises:
        RuntimeError: If any rank disagrees on gradient presence.
    """
    flags = torch.tensor(
        [1 if param.grad is not None else 0 for _, param in named_params],
        dtype=torch.int32,
        device=device,
    )
    min_flags = flags.clone()
    max_flags = flags.clone()
    dist.all_reduce(min_flags, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_flags, op=dist.ReduceOp.MAX)
    if not torch.equal(min_flags, max_flags):
        mismatched = [
            named_params[idx][0]
            for idx in torch.nonzero(min_flags != max_flags, as_tuple=False).flatten().tolist()
        ]
        raise RuntimeError(
            f"Gradient presence differs across ranks for {len(mismatched)} parameters: "
            + ", ".join(mismatched[:10])
        )
    return [bool(flag) for flag in min_flags.tolist()]


def _gather_full_cpu_fp32_rank0(
    tensor: torch.Tensor,
    *,
    rank: int,
) -> torch.Tensor | None:
    """Materialize a DTensor collectively across ranks and retain CPU FP32 only on rank 0."""
    full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
    if rank != 0:
        del full
        return None
    return full.detach().to(device="cpu", dtype=torch.float32, copy=True)


def _unpack_torchturbo_moe_grads(
    fc1_grad: torch.Tensor,
    fc2_grad: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    expert_prefix: str,
) -> dict[str, torch.Tensor]:
    """Unpack TorchTurbo GroupedMLP gradients into stacked upstream expert layouts.

    Args:
        fc1_grad: Packed gate+up gradient with shape ``[E * H, 2 * I]``.
        fc2_grad: Packed down gradient with shape ``[E * I, H]``.
        num_experts: Number of routed experts ``E``.
        hidden_size: Hidden size ``H``.
        moe_intermediate_size: Expert intermediate size ``I``.
        expert_prefix: Canonical prefix ending in ``experts.``.

    Returns:
        Mapping for ``all_gate_proj.weight``, ``all_up_proj.weight``, and ``all_down_proj.weight``.

    Raises:
        ValueError: If packed shapes do not match the expected global dimensions.
    """
    expected_fc1 = (num_experts * hidden_size, 2 * moe_intermediate_size)
    expected_fc2 = (num_experts * moe_intermediate_size, hidden_size)
    if tuple(fc1_grad.shape) != expected_fc1:
        raise ValueError(
            f"Unexpected fc1_linear gradient shape: expected {expected_fc1}, got {tuple(fc1_grad.shape)}."
        )
    if tuple(fc2_grad.shape) != expected_fc2:
        raise ValueError(
            f"Unexpected fc2_linear gradient shape: expected {expected_fc2}, got {tuple(fc2_grad.shape)}."
        )

    w1 = (
        fc1_grad.contiguous()
        .view(num_experts, hidden_size, 2 * moe_intermediate_size)
        .transpose(1, 2)
        .contiguous()
    )
    w2 = (
        fc2_grad.contiguous()
        .view(num_experts, moe_intermediate_size, hidden_size)
        .transpose(1, 2)
        .contiguous()
    )
    return {
        f"{expert_prefix}all_gate_proj.weight": w1[:, :moe_intermediate_size, :],
        f"{expert_prefix}all_up_proj.weight": w1[:, moe_intermediate_size:, :],
        f"{expert_prefix}all_down_proj.weight": w2,
    }


def _collect_torchturbo_grads(
    module: torch.nn.Module,
    cfg: Any,
    *,
    target_names: set[str] | None,
    moe_prefix: str,
    device: torch.device,
    rank: int,
) -> dict[str, torch.Tensor]:
    """Collect canonical CPU FP32 gradients on rank 0 for TorchTurbo E2E or isolated layers."""
    named_params = list(module.named_parameters())
    present = _verify_grad_presence_across_ranks(named_params, device)

    router_name = f"{moe_prefix}router.weight"
    gate_name = f"{moe_prefix}gate.weight"
    expert_prefix = f"{moe_prefix}experts."
    fc1_name = f"{expert_prefix}fc1_linear.weight"
    fc2_name = f"{expert_prefix}fc2_linear.weight"

    params_by_name = dict(named_params)
    presence_by_name = {name: flag for (name, _), flag in zip(named_params, present, strict=True)}
    has_fc1 = fc1_name in params_by_name
    has_fc2 = fc2_name in params_by_name
    if has_fc1 != has_fc2:
        raise RuntimeError(
            f"Incomplete packed MoE parameter pair for {expert_prefix}: fc1={has_fc1}, fc2={has_fc2}."
        )
    if has_fc1 and presence_by_name[fc1_name] != presence_by_name[fc2_name]:
        raise RuntimeError(f"Incomplete packed MoE gradients for {expert_prefix}.")

    grads: dict[str, torch.Tensor] = {}
    packed_grads: dict[str, torch.Tensor] = {}
    for (name, param), has_grad in zip(named_params, present, strict=True):
        if not has_grad:
            continue
        is_packed = name in (fc1_name, fc2_name)
        canonical_name = gate_name if name == router_name else name
        if not is_packed:
            if name.startswith(expert_prefix):
                continue
            if target_names is not None and canonical_name not in target_names:
                continue

        grad = param.grad
        if grad is None:
            raise RuntimeError(f"Gradient disappeared after presence check for {name}.")
        full_grad = _gather_full_cpu_fp32_rank0(grad, rank=rank)
        if full_grad is None:
            continue
        if is_packed:
            packed_grads[name] = full_grad
        else:
            grads[canonical_name] = full_grad

    if rank == 0 and fc1_name in packed_grads and fc2_name in packed_grads:
        grads.update(
            _unpack_torchturbo_moe_grads(
                packed_grads[fc1_name],
                packed_grads[fc2_name],
                num_experts=int(cfg.num_experts),
                hidden_size=int(cfg.hidden_size),
                moe_intermediate_size=int(cfg.moe_intermediate_size),
                expert_prefix=expert_prefix,
            )
        )
    return grads


def _parse_upstream_expert_name(
    name: str,
    *,
    expert_prefix: str,
) -> tuple[int, str] | None:
    """Parse ``<expert_prefix><idx>.<proj>.weight`` into ``(idx, proj)``."""
    if not name.startswith(expert_prefix):
        return None
    parts = name[len(expert_prefix) :].split(".")
    if len(parts) != 3:
        return None
    idx_str, proj, suffix = parts
    if not idx_str.isdecimal() or proj not in _EXPERT_PROJECTIONS or suffix != "weight":
        return None
    return int(idx_str), proj


def _expected_upstream_layer_names(
    layer: torch.nn.Module,
    *,
    moe_prefix: str = "mlp.",
) -> set[str]:
    """Derive expected canonical gradient names for one isolated upstream decoder layer."""
    names: set[str] = set()
    expert_prefix = f"{moe_prefix}experts."
    for name, param in layer.named_parameters():
        if not param.requires_grad:
            continue
        parsed = _parse_upstream_expert_name(name, expert_prefix=expert_prefix)
        if parsed is None:
            names.add(name)
        else:
            _, proj = parsed
            names.add(f"{expert_prefix}all_{proj}.weight")
    return names


def _active_expert_ids(topk: torch.Tensor, *, num_experts: int) -> set[int]:
    """Extract and bounds-check distinct active expert IDs from a top-k routing tensor."""
    ids = {int(v) for v in topk.reshape(-1).unique().tolist()}
    if any(idx < 0 or idx >= num_experts for idx in ids):
        raise RuntimeError(
            f"Invalid routed expert IDs for num_experts={num_experts}: {sorted(ids)}."
        )
    return ids


def _collect_upstream_grads(
    module: torch.nn.Module,
    *,
    num_experts: int,
    target_names: set[str] | None,
    moe_prefix: str,
    active_expert_ids: set[int] | None,
    device: torch.device,
    rank: int,
) -> tuple[dict[str, torch.Tensor], int]:
    """Collect canonical CPU FP32 gradients on rank 0 for upstream E2E or isolated layers.

    Active routed experts with ``param.grad is None`` raise immediately rather
    than being silently zero-filled. Only inactive routed experts are filled
    with explicit CPU FP32 zeros to match TorchTurbo's packed expert layout.
    """
    named_params = list(module.named_parameters())
    present = _verify_grad_presence_across_ranks(named_params, device)

    expert_prefix = f"{moe_prefix}experts."
    expert_keys: dict[str, tuple[int, str]] = {}
    expert_params: dict[tuple[int, str], torch.nn.Parameter] = {}
    zero_grad_experts: set[int] = set()
    missing_active: list[str] = []

    for (name, param), has_grad in zip(named_params, present, strict=True):
        parsed = _parse_upstream_expert_name(name, expert_prefix=expert_prefix)
        if parsed is None:
            continue
        e_idx, proj = parsed
        if not (0 <= e_idx < num_experts):
            raise RuntimeError(f"Expert index {e_idx} outside [0, {num_experts}).")
        if parsed in expert_params:
            raise RuntimeError(f"Duplicate upstream expert parameter {name}.")
        expert_keys[name] = parsed
        expert_params[parsed] = param
        if not has_grad:
            if active_expert_ids is not None and e_idx in active_expert_ids:
                missing_active.append(name)
            else:
                zero_grad_experts.add(e_idx)

    if missing_active:
        raise RuntimeError(
            "Active routed experts are missing gradients: " + ", ".join(missing_active[:10])
        )

    if expert_params:
        for proj in _EXPERT_PROJECTIONS:
            expected_shape: tuple[int, ...] | None = None
            for e_idx in range(num_experts):
                key = (e_idx, proj)
                if key not in expert_params:
                    raise RuntimeError(
                        f"Missing upstream expert parameter {expert_prefix}{e_idx}.{proj}.weight."
                    )
                shape = tuple(expert_params[key].shape)
                if expected_shape is None:
                    expected_shape = shape
                elif shape != expected_shape:
                    raise RuntimeError(
                        f"Inconsistent {proj} shape for expert {e_idx}: expected {expected_shape}, got {shape}."
                    )

    grads: dict[str, torch.Tensor] = {}
    expert_grads: dict[tuple[int, str], torch.Tensor] = {}
    for (name, param), has_grad in zip(named_params, present, strict=True):
        parsed = expert_keys.get(name)
        if parsed is None and target_names is not None and name not in target_names:
            continue
        if not has_grad:
            if parsed is not None and rank == 0:
                expert_grads[parsed] = torch.zeros(
                    tuple(param.shape), dtype=torch.float32, device="cpu"
                )
            continue

        grad = param.grad
        if grad is None:
            raise RuntimeError(f"Gradient disappeared after presence check for {name}.")
        full_grad = _gather_full_cpu_fp32_rank0(grad, rank=rank)
        if full_grad is None:
            continue
        if parsed is None:
            grads[name] = full_grad
        else:
            expert_grads[parsed] = full_grad

    if rank == 0 and expert_params:
        for proj in _EXPERT_PROJECTIONS:
            grads[f"{expert_prefix}all_{proj}.weight"] = torch.stack(
                [expert_grads[(e_idx, proj)] for e_idx in range(num_experts)],
                dim=0,
            )

    return grads, len(zero_grad_experts)


def _make_isolated_grad_outputs(
    seq_len: int,
    hidden_size: int,
    *,
    seed: int,
) -> dict[int, torch.Tensor]:
    """Build deterministic CPU BF16 output-gradient tensors shared identically across ranks."""
    grad_outputs: dict[int, torch.Tensor] = {}
    for layer_idx, _ in ISOLATED_LAYERS:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + layer_idx)
        grad_outputs[layer_idx] = torch.randn(
            (1, seq_len, hidden_size),
            generator=gen,
            dtype=torch.bfloat16,
            device="cpu",
        )
    return grad_outputs


def _checked_loss_value(loss: torch.Tensor, *, name: str, device: torch.device) -> float:
    """Verify scalar loss finiteness consistently across all ranks."""
    loss_val = float(loss.detach().float().item())
    invalid = torch.tensor(
        [0 if math.isfinite(loss_val) else 1],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if int(invalid.item()) != 0:
        raise RuntimeError(f"{name} produced a non-finite loss (local={loss_val}).")
    return loss_val


def _resolve_torchturbo_ops() -> dict[str, str]:
    """Resolve active CUDA TorchTurbo operator provider names from the live dispatcher."""
    from torchturbo.ops import get_ops

    dispatcher = get_ops()
    resolved: dict[str, str] = {}
    for op_name in _ALIGNMENT_OPS:
        try:
            impl = dispatcher.get_impl(op_name)
            resolved[op_name] = impl.op_spec().impl_name
        except RuntimeError:
            resolved[op_name] = "unresolved"
    return resolved


def _json_default(value: Any) -> Any:
    """Convert Path, Enum, dtype, device, Tensor, set, and dataclass values for JSON."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Unsupported JSON value of type {type(value).__qualname__}.")


def _build_alignment_engine_config(args: argparse.Namespace) -> Any:
    """Load TorchTurbo's CUDA YAML config and apply deterministic alignment overrides."""
    from torchturbo.engine.args import parse_torchturbo_args
    from torchturbo.engine.backends.fsdp2.config import CPUOffloadConfig, CPUOffloadMode
    from torchturbo.engine.config import (
        DistributedBackend,
        MixedPrecisionPolicy as EngineMixedPrecisionPolicy,
        build_from_args,
    )

    tt_args, remaining = parse_torchturbo_args(["--tt_config", str(args.tt_config)])
    if remaining:
        raise ValueError(f"Unexpected arguments parsing {args.tt_config}: {remaining}.")
    engine_config = build_from_args(tt_args)
    engine_config.backend = DistributedBackend.FSDP2
    engine_config.mixed_precision = EngineMixedPrecisionPolicy.BF16
    engine_config.parallel_plan.sp_size = 1
    engine_config.parallel_plan.ep_size = args.ep_size
    engine_config.backend_config.cpu_offload = CPUOffloadConfig(
        enabled=args.cpu_offload != "none",
        mode=CPUOffloadMode.FULL,
    )
    engine_config.loss_chunk.enabled = not args.no_loss_chunk
    engine_config.loss_chunk.chunk_size = args.loss_chunk_size
    engine_config.moe.aux_loss_coeff = 0.0
    engine_config.moe.z_loss_coeff = 0.0
    engine_config.mtp.enabled = False
    engine_config.mtp.loss_scaling_factor = 0.0
    return engine_config


def _serialize_engine_config(engine_config: Any) -> dict[str, Any]:
    """Serialize an EngineConfig into a strict JSON-compatible dictionary."""
    raw = asdict(engine_config) if is_dataclass(engine_config) else engine_config.to_dict()
    return json.loads(json.dumps(raw, default=_json_default, allow_nan=False))


def _make_pinned_routing(
    *,
    layer_idx: int,
    reference_indices: torch.Tensor,
    reference_weights: torch.Tensor,
    pinned_layers_hit: set[int],
    probability_diffs: list[torch.Tensor],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build an instance-scoped router replacement fixing top-k expert IDs to upstream."""

    def _pinned_routing(
        self: torch.nn.Module,
        logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        accumulate_tokens_per_expert: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del input_ids, padding_mask, accumulate_tokens_per_expert

        logits_2d = logits.view(-1, self.config.num_moe_experts)
        top_indices = reference_indices.to(device=logits_2d.device, dtype=torch.long)
        if top_indices.shape[0] != logits_2d.shape[0]:
            raise RuntimeError(
                f"Pinned routing token mismatch at layer {layer_idx}: "
                f"expected {top_indices.shape[0]}, got {logits_2d.shape[0]}."
            )

        if self.score_function == "sigmoid":
            scores = torch.sigmoid(logits_2d.float())
        elif self.score_function == "softmax":
            scores = torch.softmax(logits_2d.float(), dim=-1)
        else:
            raise RuntimeError(
                f"Unsupported router score_function {self.score_function!r} at layer {layer_idx}."
            )

        selected = torch.gather(scores, dim=1, index=top_indices)
        probs_topk = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.moe_router_topk_scaling_factor:
            probs_topk = probs_topk * self.config.moe_router_topk_scaling_factor
        probs_topk = probs_topk.type_as(logits_2d)

        ref_weights = reference_weights.to(device=logits_2d.device, dtype=torch.float32)
        probability_diffs.append((probs_topk.detach().float() - ref_weights).abs().amax())
        pinned_layers_hit.add(layer_idx)

        if self.config.moe_virtual_expert_load_balance:
            return probs_topk, top_indices, top_indices

        probs = torch.zeros_like(logits_2d).scatter(1, top_indices, probs_topk)
        routing_map = torch.zeros_like(logits_2d, dtype=torch.bool).scatter(1, top_indices, True)
        order = top_indices.float().argsort(dim=-1)
        expert_indices = torch.gather(top_indices, dim=1, index=order)
        return probs, routing_map, expert_indices

    return _pinned_routing


def _run_torchturbo_path(
    args: argparse.Namespace,
    input_ids: list[int],
    labels: list[int],
    target_names: set[str],
    saved_inputs: dict[int, torch.Tensor],
    saved_topk: dict[int, torch.Tensor],
    saved_topk_weights: dict[int, torch.Tensor],
    grad_outputs: dict[int, torch.Tensor],
    moe_layer_idx: int = 1,
) -> dict[str, Any]:
    """Run free-routing E2E, pinned-routing E2E, and isolated layer checks on TorchTurbo FSDP2."""
    from torchturbo.engine import TorchTurboEngine

    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    engine_config = _build_alignment_engine_config(args)
    effective_engine_config = _serialize_engine_config(engine_config)
    engine = TorchTurboEngine(engine_config)
    model = engine.prepare_model(
        model_name_or_path=args.model,
        torch_dtype=torch.bfloat16,
    )
    model.train()
    resolved_ops = _resolve_torchturbo_ops()

    seq_len = len(input_ids)
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    batch = {
        "input_ids": torch.tensor([input_ids], dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "position_ids": position_ids,
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": seq_len,
        "max_length_k": seq_len,
    }
    moe_prefix = f"model.layers.{moe_layer_idx}.mlp."

    # 1. Full 24-layer E2E with unmodified free routing.
    free_topk: dict[int, torch.Tensor] = {}
    with ExitStack() as hook_stack:
        for layer_idx in sorted(saved_topk):
            def _make_router_hook(idx: int) -> Callable[..., None]:
                def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                    if idx not in free_topk:
                        free_topk[idx] = out[2].detach().to(device="cpu", dtype=torch.long, copy=True)

                return _hook

            handle = model.model.layers[layer_idx].mlp.router.register_forward_hook(
                _make_router_hook(layer_idx)
            )
            hook_stack.callback(handle.remove)

        model.zero_grad(set_to_none=True)
        loss_free = engine.compute_loss(model, dict(batch), return_outputs=False)
        loss_free_val = _checked_loss_value(loss_free, name="TorchTurbo free E2E", device=device)
        loss_free.backward()
        torch.cuda.synchronize()

    if set(free_topk) != set(saved_topk):
        raise RuntimeError(
            f"Incomplete TorchTurbo free routing capture: expected {sorted(saved_topk)}, "
            f"got {sorted(free_topk)}."
        )

    grads_free = _collect_torchturbo_grads(
        model,
        model.config,
        target_names=target_names,
        moe_prefix=moe_prefix,
        device=device,
        rank=rank,
    )
    del loss_free

    # 2. Full 24-layer E2E with instance-scoped MoE top-k indices pinned to upstream.
    pinned_layers_hit: set[int] = set()
    probability_diffs: list[torch.Tensor] = []
    with ExitStack() as routing_stack:
        for layer_idx in sorted(saved_topk):
            router = model.model.layers[layer_idx].mlp.router
            pinned_fn = _make_pinned_routing(
                layer_idx=layer_idx,
                reference_indices=saved_topk[layer_idx],
                reference_weights=saved_topk_weights[layer_idx],
                pinned_layers_hit=pinned_layers_hit,
                probability_diffs=probability_diffs,
            )
            routing_stack.enter_context(
                patch.object(router, "routing", MethodType(pinned_fn, router))
            )

        model.zero_grad(set_to_none=True)
        loss_pinned = engine.compute_loss(model, dict(batch), return_outputs=False)
        loss_pinned_val = _checked_loss_value(
            loss_pinned, name="TorchTurbo pinned E2E", device=device
        )
        # Keep instance patches active across backward for activation-checkpoint recomputation.
        loss_pinned.backward()
        torch.cuda.synchronize()

    if pinned_layers_hit != set(saved_topk):
        raise RuntimeError(
            f"Pinned routing missed layers: expected {sorted(saved_topk)}, "
            f"hit {sorted(pinned_layers_hit)}."
        )
    max_prob_diff_t = torch.stack(probability_diffs).amax()
    dist.all_reduce(max_prob_diff_t, op=dist.ReduceOp.MAX)
    max_pinned_prob_abs_diff = float(max_prob_diff_t.item())
    if not math.isfinite(max_pinned_prob_abs_diff):
        raise FloatingPointError("Non-finite pinned routing probability discrepancy.")

    grads_pinned = _collect_torchturbo_grads(
        model,
        model.config,
        target_names=target_names,
        moe_prefix=moe_prefix,
        device=device,
        rank=rank,
    )
    del loss_pinned, probability_diffs, max_prob_diff_t

    # 3. Isolated single-layer forward+backward on identical inputs and grad_outputs.
    pos_emb = model.model.rotary_emb(saved_inputs[0].to(device=device), position_ids)
    isolated: dict[int, dict[str, Any]] = {}
    for layer_idx, _ in ISOLATED_LAYERS:
        layer = model.model.layers[layer_idx]
        iso_topk: list[torch.Tensor] = []
        with ExitStack() as iso_stack:
            if layer_idx in saved_topk:
                def _capture_iso(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                    if not iso_topk:
                        iso_topk.append(
                            out[2].detach().to(device="cpu", dtype=torch.long, copy=True)
                        )

                handle = layer.mlp.router.register_forward_hook(_capture_iso)
                iso_stack.callback(handle.remove)

            model.zero_grad(set_to_none=True)
            x = saved_inputs[layer_idx].to(device=device).detach().clone().requires_grad_(True)
            out = layer(
                x,
                attention_mask=None,
                position_ids=position_ids,
                position_embeddings=pos_emb,
                cu_seqlens=cu_seqlens,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=seq_len,
                max_length_k=seq_len,
            )[0]
            out.backward(grad_outputs[layer_idx].to(device=device, dtype=out.dtype))
            torch.cuda.synchronize()

        tensors = _collect_torchturbo_grads(
            layer,
            model.config,
            target_names=None,
            moe_prefix="mlp.",
            device=device,
            rank=rank,
        )
        if rank == 0:
            tensors["layer_output"] = out.detach().to(device="cpu", dtype=torch.float32, copy=True)
            if x.grad is None:
                raise RuntimeError(f"Isolated TorchTurbo layer {layer_idx} input has no grad.")
            tensors["layer_input_grad"] = x.grad.detach().to(
                device="cpu", dtype=torch.float32, copy=True
            )
            isolated[layer_idx] = {
                "tensors": tensors,
                "topk": iso_topk[0] if iso_topk else None,
            }
        del out, x

    model.zero_grad(set_to_none=True)
    del model, engine, batch, pos_emb
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    return {
        "loss_free": loss_free_val,
        "grads_free": grads_free,
        "free_topk": free_topk,
        "loss_pinned": loss_pinned_val,
        "grads_pinned": grads_pinned,
        "pinned_layers_hit": sorted(pinned_layers_hit),
        "all_moe_layers_pinned": pinned_layers_hit == set(saved_topk),
        "max_pinned_prob_abs_diff": max_pinned_prob_abs_diff,
        "isolated": isolated,
        "effective_engine_config": effective_engine_config,
        "resolved_ops": resolved_ops,
    }


def _install_upstream_compatibility(stack: ExitStack) -> None:
    """Install scoped Transformers 5.x compatibility shims for upstream Ling-3.0-tiny code."""
    import transformers.modeling_rope_utils as tf_rope_utils
    import transformers.utils.import_utils as tf_import_utils

    if "is_torch_fx_available" not in vars(tf_import_utils):
        stack.enter_context(
            patch.object(
                tf_import_utils,
                "is_torch_fx_available",
                lambda: False,
                create=True,
            )
        )

    if "default" not in tf_rope_utils.ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config: Any, device: torch.device | None = None, **kwargs: Any):
            del kwargs
            dim = int(config.head_dim * config.partial_rotary_factor)
            inv_freq = 1.0 / (
                config.rope_theta
                ** (
                    torch.arange(0, dim, 2, dtype=torch.int64).to(
                        device=device, dtype=torch.float32
                    )
                    / dim
                )
            )
            return inv_freq, 1.0

        stack.enter_context(
            patch.dict(tf_rope_utils.ROPE_INIT_FUNCTIONS, {"default": _default_rope_init})
        )


def _run_upstream_fsdp2_path(
    args: argparse.Namespace,
    input_ids: list[int],
    labels: list[int],
    target_names: set[str],
    moe_layer_idx: int = 1,
) -> dict[str, Any]:
    """Run E2E and isolated-layer BF16 forward+backward on upstream HF FSDP2 model."""
    from safetensors.torch import load_file
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask

    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())

    with ExitStack() as compat_stack:
        _install_upstream_compatibility(compat_stack)

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        # Load directly from checkpoint dynamic modules so AutoModelForCausalLM's
        # TorchTurbo registration cannot intercept the upstream reference path.
        upstream_cfg_cls = get_class_from_dynamic_module(
            "configuration_bailing_moe_v3.BailingMoeV3Config",
            args.model,
            local_files_only=True,
        )
        upstream_model_cls = get_class_from_dynamic_module(
            "modeling_bailing_moe_v3.BailingMoeV3ForCausalLM",
            args.model,
            local_files_only=True,
        )
        upstream_cfg = upstream_cfg_cls.from_pretrained(args.model, local_files_only=True)
        upstream_cfg._attn_implementation = "eager"
        if isinstance(upstream_cfg.rope_scaling, dict) and "factor" not in upstream_cfg.rope_scaling:
            upstream_cfg.rope_scaling = {**upstream_cfg.rope_scaling, "factor": 1.0}

        with torch.device("meta"):
            model = upstream_model_cls(upstream_cfg)
        if "torchturbo" in type(model).__module__:
            raise RuntimeError(
                f"Upstream reference unexpectedly resolved to TorchTurbo class: {type(model)}."
            )
        model.to_empty(device="cpu")

        model_dir = Path(args.model)
        index_data = json.loads(
            (model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        shard_files = sorted(set(index_data["weight_map"].values()))
        state_dict: dict[str, torch.Tensor] = {}
        for shard_name in shard_files:
            shard = load_file(str(model_dir / shard_name), device="cpu")
            duplicates = state_dict.keys() & shard.keys()
            if duplicates:
                raise RuntimeError(
                    f"Duplicate safetensors keys in {shard_name}: {sorted(duplicates)[:5]}."
                )
            state_dict.update(shard)
        missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Upstream safetensors load mismatch: missing={len(missing)} ({missing[:5]}), "
                f"unexpected={len(unexpected)} ({unexpected[:5]})."
            )
        del state_dict
        model.requires_grad_(True)

        rotary_emb = model.model.rotary_emb
        inv_freq, rotary_emb.attention_scaling = rotary_emb.rope_init_fn(
            rotary_emb.config, torch.device("cpu")
        )
        rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
        rotary_emb.original_inv_freq = inv_freq

        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        for param in model.parameters():
            if param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

        world_size = dist.get_world_size()
        mesh = init_device_mesh("cuda", (world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        offload_policy = (
            CPUOffloadPolicy() if args.cpu_offload == "full" else OffloadPolicy()
        )
        for layer in model.model.layers:
            fully_shard(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                offload_policy=offload_policy,
                reshard_after_forward=True,
            )
        fully_shard(
            model,
            mesh=mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=True,
        )
        model.train()

        seq_len = len(input_ids)
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
        labels_t = torch.tensor([labels], dtype=torch.long, device=device)
        attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)

        num_experts = int(model.config.num_experts)
        expected_isolated_names = {
            layer_idx: _expected_upstream_layer_names(model.model.layers[layer_idx])
            | {"layer_output", "layer_input_grad"}
            for layer_idx, _ in ISOLATED_LAYERS
        }

        saved_inputs: dict[int, torch.Tensor] = {}
        saved_topk: dict[int, torch.Tensor] = {}
        saved_topk_weights: dict[int, torch.Tensor] = {}
        with ExitStack() as hook_stack:
            for layer_idx, _ in ISOLATED_LAYERS:
                def _make_pre_hook(idx: int) -> Callable[..., None]:
                    def _hook(_mod: torch.nn.Module, inp: tuple[Any, ...]) -> None:
                        if idx not in saved_inputs:
                            saved_inputs[idx] = inp[0].detach().to(device="cpu", copy=True)

                    return _hook

                handle = model.model.layers[layer_idx].register_forward_pre_hook(
                    _make_pre_hook(layer_idx)
                )
                hook_stack.callback(handle.remove)

            for layer_idx in range(
                model.config.first_k_dense_replace, model.config.num_hidden_layers
            ):
                def _make_gate_hook(idx: int) -> Callable[..., None]:
                    def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                        if idx not in saved_topk:
                            saved_topk[idx] = out[0].detach().to(
                                device="cpu", dtype=torch.long, copy=True
                            )
                            saved_topk_weights[idx] = out[1].detach().to(
                                device="cpu", dtype=torch.float32, copy=True
                            )

                    return _hook

                handle = model.model.layers[layer_idx].mlp.gate.register_forward_hook(
                    _make_gate_hook(layer_idx)
                )
                hook_stack.callback(handle.remove)

            outputs = model(
                input_ids=ids_t,
                attention_mask=attn_mask,
                position_ids=position_ids,
                labels=labels_t,
                use_cache=False,
            )
            loss = outputs.loss
            loss_val = _checked_loss_value(loss, name="Upstream FSDP2 E2E", device=device)
            loss.backward()
            torch.cuda.synchronize()

        grads, num_zero_grad_experts = _collect_upstream_grads(
            model,
            num_experts=num_experts,
            target_names=target_names,
            moe_prefix=f"model.layers.{moe_layer_idx}.mlp.",
            active_expert_ids=_active_expert_ids(
                saved_topk[moe_layer_idx], num_experts=num_experts
            ),
            device=device,
            rank=rank,
        )

        # Isolated single-layer forward+backward on representative layers (L0, L1, L3).
        grad_outputs_cpu = _make_isolated_grad_outputs(
            seq_len,
            int(model.config.hidden_size),
            seed=args.seed,
        )
        first_input_gpu = saved_inputs[0].to(device=device)
        causal_4d = _prepare_4d_causal_attention_mask(attn_mask, (1, seq_len), first_input_gpu, 0)
        pos_emb = model.model.rotary_emb(first_input_gpu, position_ids)

        isolated: dict[int, dict[str, Any]] = {}
        for layer_idx, _ in ISOLATED_LAYERS:
            layer = model.model.layers[layer_idx]
            iso_topk: list[torch.Tensor] = []
            with ExitStack() as iso_stack:
                if layer_idx in saved_topk:
                    def _capture_iso(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
                        if not iso_topk:
                            iso_topk.append(
                                out[0].detach().to(device="cpu", dtype=torch.long, copy=True)
                            )

                    handle = layer.mlp.gate.register_forward_hook(_capture_iso)
                    iso_stack.callback(handle.remove)

                model.zero_grad(set_to_none=True)
                x = saved_inputs[layer_idx].to(device=device).detach().clone().requires_grad_(True)
                out = layer(
                    x,
                    attention_mask=causal_4d,
                    position_ids=position_ids,
                    position_embeddings=pos_emb,
                )[0]
                out.backward(grad_outputs_cpu[layer_idx].to(device=device, dtype=out.dtype))
                torch.cuda.synchronize()

            active_ids = (
                _active_expert_ids(iso_topk[0], num_experts=num_experts)
                if iso_topk
                else None
            )
            tensors, num_layer_zero = _collect_upstream_grads(
                layer,
                num_experts=num_experts,
                target_names=None,
                moe_prefix="mlp.",
                active_expert_ids=active_ids,
                device=device,
                rank=rank,
            )
            if rank == 0:
                tensors["layer_output"] = out.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                )
                if x.grad is None:
                    raise RuntimeError(f"Isolated upstream layer {layer_idx} input has no grad.")
                tensors["layer_input_grad"] = x.grad.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                )
                isolated[layer_idx] = {
                    "tensors": tensors,
                    "topk": iso_topk[0] if iso_topk else None,
                    "num_zero_grad_experts": num_layer_zero,
                }
            del out, x

        model.zero_grad(set_to_none=True)
        del model, outputs, loss, causal_4d, pos_emb, first_input_gpu

    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    return {
        "loss": loss_val,
        "grads": grads,
        "num_zero_grad_experts": num_zero_grad_experts,
        "saved_inputs": saved_inputs,
        "saved_topk": saved_topk,
        "saved_topk_weights": saved_topk_weights,
        "grad_outputs": grad_outputs_cpu,
        "isolated": isolated,
        "expected_isolated_names": expected_isolated_names,
    }


def _package_version(distribution: str) -> str | None:
    """Return an installed distribution version, or None when absent."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _git_output(repo_root: Path, git_args: Sequence[str]) -> str | None:
    """Run a read-only Git command in ``repo_root`` without touching locks."""
    try:
        completed = subprocess.run(
            ["git", "--no-optional-locks", *git_args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _collect_provenance() -> dict[str, Any]:
    """Collect Git revision, working-tree cleanliness, and library versions."""
    repo_root = Path(__file__).resolve().parents[3]
    git_head = _git_output(repo_root, ("rev-parse", "HEAD"))
    git_status = _git_output(repo_root, ("status", "--porcelain", "--untracked-files=normal"))
    return {
        "git_head": git_head,
        "working_tree_dirty": None if git_status is None else bool(git_status),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "transformers_version": _package_version("transformers"),
        "ms_swift_version": _package_version("ms-swift"),
        "fla_core_version": _package_version("fla-core"),
        "flash_attn_version": _package_version("flash-attn"),
    }


def _compute_routing_flip_stats(
    ref_topk: torch.Tensor,
    tt_topk: torch.Tensor,
    *,
    num_experts: int | None = None,
) -> dict[str, Any]:
    """Compare selected top-k expert sets per token between upstream and TorchTurbo.

    Args:
        ref_topk: Upstream top-k expert IDs with shape ``[num_tokens, topk]``.
        tt_topk: TorchTurbo top-k expert IDs with the same shape.
        num_experts: Optional exclusive upper bound for expert IDs.

    Returns:
        Dictionary of token-level and slot-level routing disagreement statistics.

    Raises:
        ValueError: If shapes, counts, dtypes, uniqueness, or bounds are invalid.
    """
    if ref_topk.ndim != 2:
        raise ValueError(
            f"Expected 2D reference top-k tensor, got shape {tuple(ref_topk.shape)}."
        )
    if ref_topk.shape != tt_topk.shape:
        raise ValueError(
            f"Routing shape mismatch: reference {tuple(ref_topk.shape)} vs "
            f"TorchTurbo {tuple(tt_topk.shape)}."
        )
    if ref_topk.dtype.is_floating_point or ref_topk.dtype == torch.bool:
        raise ValueError(f"Reference top-k must be integer, got {ref_topk.dtype}.")
    if tt_topk.dtype.is_floating_point or tt_topk.dtype == torch.bool:
        raise ValueError(f"TorchTurbo top-k must be integer, got {tt_topk.dtype}.")

    num_tokens, topk = ref_topk.shape
    if num_tokens <= 0 or topk <= 0:
        raise ValueError(
            f"Routing comparison requires positive dimensions, got {(num_tokens, topk)}."
        )
    if num_experts is not None:
        if type(num_experts) is not int or num_experts <= 0:
            raise ValueError(f"num_experts must be a positive int, got {num_experts!r}.")
        if topk > num_experts:
            raise ValueError(f"topk={topk} exceeds num_experts={num_experts}.")

    ref_rows = ref_topk.detach().to(device="cpu", dtype=torch.long).tolist()
    tt_rows = tt_topk.detach().to(device="cpu", dtype=torch.long).tolist()

    num_flipped_tokens = 0
    num_mismatched_slots = 0
    for tok_idx, (ref_row, tt_row) in enumerate(zip(ref_rows, tt_rows, strict=True)):
        for label, row in (("reference", ref_row), ("TorchTurbo", tt_row)):
            if len(set(row)) != topk:
                raise ValueError(f"Duplicate {label} expert IDs at token {tok_idx}: {row!r}.")
            if num_experts is not None and any(e < 0 or e >= num_experts for e in row):
                raise ValueError(
                    f"Out-of-range {label} expert IDs at token {tok_idx}: {row!r} "
                    f"(expected [0, {num_experts}))."
                )
        diff = len(set(ref_row) - set(tt_row))
        if diff > 0:
            num_flipped_tokens += 1
            num_mismatched_slots += diff

    num_total_slots = num_tokens * topk
    return {
        "num_tokens": num_tokens,
        "topk": topk,
        "num_flipped_tokens": num_flipped_tokens,
        "num_mismatched_slots": num_mismatched_slots,
        "num_total_slots": num_total_slots,
        "token_flip_rate": num_flipped_tokens / num_tokens,
        "slot_mismatch_rate": num_mismatched_slots / num_total_slots,
    }


def validate_gradient_coverage(
    grads_tt: Mapping[str, torch.Tensor],
    grads_ref: Mapping[str, torch.Tensor],
    expected_names: set[str],
) -> dict[str, Any]:
    """Verify both TorchTurbo and upstream provide every expected gradient.

    Args:
        grads_tt: TorchTurbo gradients keyed by canonical parameter name.
        grads_ref: Upstream gradients keyed by canonical parameter name.
        expected_names: Complete non-empty set of required parameter names.

    Returns:
        Coverage counts and empty missing-parameter lists.

    Raises:
        ValueError: If ``expected_names`` is empty.
        RuntimeError: If either side is missing any expected gradient.
    """
    if not expected_names:
        raise ValueError("Gradient coverage validation requires a non-empty expected set.")
    missing_tt = sorted(expected_names - grads_tt.keys())
    missing_ref = sorted(expected_names - grads_ref.keys())
    if missing_tt or missing_ref:
        raise RuntimeError(
            f"Incomplete gradient coverage: missing_tt={missing_tt!r}, missing_ref={missing_ref!r}."
        )
    return {
        "num_expected": len(expected_names),
        "num_compared": len(expected_names),
        "missing_tt": [],
        "missing_ref": [],
    }


def _compute_grad_report(
    grads_tt: Mapping[str, torch.Tensor],
    grads_ref: Mapping[str, torch.Tensor],
    *,
    expected_names: set[str] | None = None,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Compute per-parameter FP64 relative L2 gradient errors with strict validation.

    Args:
        grads_tt: TorchTurbo gradients keyed by canonical parameter name.
        grads_ref: Reference gradients keyed by canonical parameter name.
        expected_names: Optional complete set of expected names. When omitted,
            both mappings must be non-empty and share identical key sets.

    Returns:
        Tuple of ``(rows, max_rel_l2, coverage)``.

    Raises:
        ValueError: If ``expected_names`` is empty or tensor shapes differ.
        RuntimeError: If gradient mappings are empty or have missing keys.
        FloatingPointError: If any tensor or derived metric is non-finite.
    """
    if expected_names is not None:
        coverage = validate_gradient_coverage(grads_tt, grads_ref, expected_names)
        names = sorted(expected_names)
    else:
        if not grads_ref or not grads_tt:
            raise RuntimeError("Gradient comparison requires non-empty gradient mappings.")
        if grads_tt.keys() != grads_ref.keys():
            missing_tt = sorted(grads_ref.keys() - grads_tt.keys())
            missing_ref = sorted(grads_tt.keys() - grads_ref.keys())
            raise RuntimeError(
                f"Gradient key sets differ: missing_tt={missing_tt!r}, missing_ref={missing_ref!r}."
            )
        names = sorted(grads_ref)
        coverage = validate_gradient_coverage(grads_tt, grads_ref, set(names))

    rows: list[dict[str, Any]] = []
    max_rel_l2 = 0.0
    for name in names:
        g_tt = grads_tt[name].detach()
        g_ref = grads_ref[name].detach()
        if g_tt.shape != g_ref.shape:
            raise ValueError(
                f"Gradient shape mismatch for {name}: TorchTurbo {tuple(g_tt.shape)} vs "
                f"reference {tuple(g_ref.shape)}."
            )
        if not bool(torch.isfinite(g_ref).all().item()):
            raise FloatingPointError(f"Non-finite reference gradient for {name}.")
        if not bool(torch.isfinite(g_tt).all().item()):
            raise FloatingPointError(f"Non-finite TorchTurbo gradient for {name}.")

        diff = g_tt - g_ref
        diff_norm = float(torch.linalg.vector_norm(diff, dtype=torch.float64).item())
        ref_norm = float(torch.linalg.vector_norm(g_ref, dtype=torch.float64).item())
        tt_norm = float(torch.linalg.vector_norm(g_tt, dtype=torch.float64).item())
        max_abs_diff = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
        rel_l2 = diff_norm / (ref_norm + EPS)

        if not all(
            math.isfinite(v) for v in (diff_norm, ref_norm, tt_norm, max_abs_diff, rel_l2)
        ):
            raise FloatingPointError(f"Non-finite gradient metric for {name}.")

        max_rel_l2 = max(max_rel_l2, rel_l2)
        rows.append(
            {
                "parameter": name,
                "shape": list(g_ref.shape),
                "ref_l2": ref_norm,
                "tt_l2": tt_norm,
                "diff_l2": diff_norm,
                "max_abs_diff": max_abs_diff,
                "rel_l2": rel_l2,
                "ref_is_zero": ref_norm == 0.0,
                "within_5pct": rel_l2 <= 0.05,
            }
        )
    return rows, max_rel_l2, coverage


def _is_finite_number(value: Any) -> bool:
    """Return True if ``value`` is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _has_full_coverage(entry: Mapping[str, Any]) -> bool:
    """Check that ``grad_coverage`` reports complete, non-empty coverage."""
    cov = entry.get("grad_coverage")
    if not isinstance(cov, dict):
        return False
    num_expected = cov.get("num_expected")
    num_compared = cov.get("num_compared")
    return (
        type(num_expected) is int
        and type(num_compared) is int
        and num_expected > 0
        and num_compared == num_expected
        and cov.get("missing_tt") == []
        and cov.get("missing_ref") == []
    )


def evaluate_alignment_acceptance(report: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate hard acceptance criteria across all three alignment views.

    Criteria:
      1. Free-routing 24L E2E: finite losses, loss error <= 1%, full grad coverage.
      2. Pinned-routing 24L E2E: finite loss, loss error <= 1%, full grad coverage,
         and all MoE layers confirmed pinned.
      3. Isolated single layers (L0, L1, L3): exact layer set present, full grad
         coverage, finite output/dx/grad errors, and all tensors <= 5%.

    Args:
        report: Combined alignment report dictionary.

    Returns:
        Tuple of ``(passed, failure_reasons)``.
    """
    reasons: list[str] = []

    if not _is_finite_number(report.get("loss_ref")):
        reasons.append("Free-routing E2E has missing or non-finite loss_ref.")
    if not _is_finite_number(report.get("loss_torchturbo")):
        reasons.append("Free-routing E2E has missing or non-finite loss_torchturbo.")
    if report.get("loss_within_1pct") is not True:
        reasons.append("Free-routing E2E failed the <= 1% loss tolerance.")
    if not _has_full_coverage(report):
        reasons.append("Free-routing E2E has incomplete gradient coverage.")

    pinned = report.get("pinned_routing_e2e")
    if not isinstance(pinned, Mapping):
        reasons.append("Missing pinned_routing_e2e section.")
    else:
        if not _is_finite_number(pinned.get("loss_torchturbo")):
            reasons.append("Pinned-routing E2E has missing or non-finite loss_torchturbo.")
        if pinned.get("loss_within_1pct") is not True:
            reasons.append("Pinned-routing E2E failed the <= 1% loss tolerance.")
        if not _has_full_coverage(pinned):
            reasons.append("Pinned-routing E2E has incomplete gradient coverage.")
        if pinned.get("all_moe_layers_pinned") is not True:
            reasons.append("Pinned-routing E2E did not confirm all MoE layers were pinned.")

    isolated = report.get("isolated_layers")
    expected_indices = [idx for idx, _ in ISOLATED_LAYERS]
    if not isinstance(isolated, list):
        reasons.append("Missing isolated_layers list.")
    else:
        seen_indices: list[int] = []
        for pos, entry in enumerate(isolated):
            if not isinstance(entry, Mapping):
                reasons.append(f"Isolated layer entry {pos} is not a mapping.")
                continue
            layer_idx = entry.get("layer_index")
            if type(layer_idx) is int:
                seen_indices.append(layer_idx)
            label = f"Isolated L{layer_idx}" if type(layer_idx) is int else f"Isolated entry {pos}"
            if not _has_full_coverage(entry):
                reasons.append(f"{label} has incomplete gradient coverage.")
            if not _is_finite_number(entry.get("output_rel_l2")):
                reasons.append(f"{label} has non-finite output_rel_l2.")
            if not _is_finite_number(entry.get("input_grad_rel_l2")):
                reasons.append(f"{label} has non-finite input_grad_rel_l2.")
            if entry.get("all_within_5pct") is not True:
                reasons.append(f"{label} failed the <= 5% tensor/gradient tolerance.")
        if sorted(seen_indices) != expected_indices:
            reasons.append(
                f"Expected isolated layers {expected_indices}, got {seen_indices}."
            )

    return len(reasons) == 0, reasons


def _format_alignment_markdown(report: Mapping[str, Any]) -> str:
    """Render the multi-view alignment report into a concise Markdown summary."""
    tmpl = report["template_audit"]
    pinned = report["pinned_routing_e2e"]
    iso_layers = report["isolated_layers"]
    flips = report["free_routing_flip_summary"]
    prov = report.get("provenance", {})
    free_cov = report.get("grad_coverage", {})
    pinned_cov = pinned.get("grad_coverage", {})
    acceptance = report.get("acceptance", {})

    md_lines = [
        "# Ling-3.0-tiny CUDA Alignment Report",
        "",
        "## Environment & Batch",
        "",
        f"- Acceptance verdict: `{'PASS' if acceptance.get('passed') else 'FAIL'}`",
        f"- GPU: `{report['world_size']} x {report['gpu_name']}` ({report['gpu_memory_gib']} GiB)",
        f"- PyTorch / CUDA: `{report['torch_version']}` / `{report['cuda_version']}`",
        f"- TorchTurbo commit: `{report['torchturbo_commit']}` "
        f"(dirty=`{prov.get('working_tree_dirty')}`)",
        f"- Sample index: `{tmpl['sample_index']}` "
        f"(tokens={tmpl['seq_len']}, supervised_next={tmpl.get('num_supervised_next_tokens')}, "
        f"sha256=`{str(tmpl.get('sample_sha256', ''))[:16]}`)",
        f"- Config: `tt_config={report.get('tt_config')}`, `ep_size={report['ep_size']}`, "
        f"`cpu_offload={report['cpu_offload']}`, "
        f"`loss_chunk={report['loss_chunk_enabled']}` (size={report['loss_chunk_size']}), "
        f"`mtp={report['mtp_enabled']}`, `aux_loss={report['moe_aux_loss_coeff']}`, "
        f"`z_loss={report['moe_z_loss_coeff']}`",
    ]
    resolved_ops = report.get("resolved_ops")
    if isinstance(resolved_ops, Mapping) and resolved_ops:
        ops_str = ", ".join(f"{k}={v}" for k, v in sorted(resolved_ops.items()))
        md_lines.append(f"- Resolved CUDA ops: `{ops_str}`")

    md_lines.extend(
        [
            "",
            "## Summary Across All Three Alignment Views (BF16)",
            "",
            "| View | Loss Ref | Loss TT | Loss Rel Err | Max Tensor/Grad Rel L2 | Median Rel L2 | Coverage | Verdict |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
            f"| 1. Full 24L E2E (Free Routing) | {report['loss_ref']:.6f} | {report['loss_torchturbo']:.6f} | "
            f"{report['loss_rel_err']:.4%} | {report['max_grad_rel_l2']:.4%} | "
            f"{report['median_grad_rel_l2']:.4%} | "
            f"{free_cov.get('num_compared', len(report['gradient_comparisons']))}/"
            f"{free_cov.get('num_expected', len(report['gradient_comparisons']))} | "
            f"Loss <= 1%: `{report['loss_within_1pct']}` (cascaded MoE flips) |",
            f"| 2. Full 24L E2E (Pinned Routing) | {report['loss_ref']:.6f} | {pinned['loss_torchturbo']:.6f} | "
            f"{pinned['loss_rel_err']:.4%} | {pinned['max_grad_rel_l2']:.4%} | "
            f"{pinned['median_grad_rel_l2']:.4%} | "
            f"{pinned_cov.get('num_compared', len(pinned['gradient_comparisons']))}/"
            f"{pinned_cov.get('num_expected', len(pinned['gradient_comparisons']))} | "
            f"Loss <= 1%: `{pinned['loss_within_1pct']}`, "
            f"{pinned['num_grads_within_5pct']}/{len(pinned['gradient_comparisons'])} <= 5% |",
        ]
    )
    for entry in iso_layers:
        cov = entry.get("grad_coverage", {})
        md_lines.append(
            f"| 3.{entry['layer_index']} Isolated L{entry['layer_index']} ({entry['layer_type']}) | "
            f"- | - | out={entry['output_rel_l2']:.4%}, dx={entry['input_grad_rel_l2']:.4%} | "
            f"{entry['max_grad_rel_l2']:.4%} | {entry['median_grad_rel_l2']:.4%} | "
            f"{cov.get('num_compared', len(entry['comparisons']))}/"
            f"{cov.get('num_expected', len(entry['comparisons']))} | "
            f"All <= 5%: `{entry['all_within_5pct']}` |"
        )

    md_lines.extend(
        [
            "",
            "## 1. Isolated Single-Layer Forward + Backward (Same Input & grad_out, BF16)",
            "",
            "Verifies TorchTurbo CUDA operators without multi-layer MoE flip cascading.",
            "",
        ]
    )
    for entry in iso_layers:
        flip_note = ""
        if entry.get("routing_flip_stats") is not None:
            rfs = entry["routing_flip_stats"]
            flip_note = (
                f", isolated MoE token flip rate: `{rfs['token_flip_rate']:.2%}` "
                f"({rfs['num_flipped_tokens']}/{rfs['num_tokens']} tokens)"
            )
        md_lines.extend(
            [
                f"### Layer {entry['layer_index']} ({entry['layer_type']})",
                "",
                f"- Output rel L2: `{entry['output_rel_l2']:.4%}`, input `dx` rel L2: `{entry['input_grad_rel_l2']:.4%}`, "
                f"max param grad rel L2: `{entry['max_grad_rel_l2']:.4%}` "
                f"(all <= 5%: `{entry['all_within_5pct']}`{flip_note})",
                "",
                "| Tensor / Parameter | Shape | Ref L2 | TT L2 | Rel L2 | <= 5% |",
                "| --- | --- | ---: | ---: | ---: | :---: |",
            ]
        )
        for row in entry["comparisons"]:
            md_lines.append(
                f"| `{row['parameter']}` | `{row['shape']}` | {row['ref_l2']:.6e} | "
                f"{row['tt_l2']:.6e} | {row['rel_l2']:.4%} | {row['within_5pct']} |"
            )
        md_lines.append("")

    md_lines.extend(
        [
            "## 2. Full 24-Layer E2E with Pinned Upstream Routing (BF16)",
            "",
            f"- Loss (upstream FSDP2): `{report['loss_ref']:.6f}`",
            f"- Loss (TorchTurbo FSDP2, pinned top-k): `{pinned['loss_torchturbo']:.6f}`",
            f"- Loss relative error: `{pinned['loss_rel_err']:.6%}` (threshold <= 1%: `{pinned['loss_within_1pct']}`)",
            f"- Pinned MoE layers: `{len(pinned.get('pinned_layers_hit', []))}` "
            f"(all pinned: `{pinned.get('all_moe_layers_pinned')}`, "
            f"max prob abs diff: `{pinned.get('max_pinned_prob_abs_diff', 0.0):.3e}`)",
            f"- Max / median gradient relative L2 error: `{pinned['max_grad_rel_l2']:.4%}` / "
            f"`{pinned['median_grad_rel_l2']:.4%}` "
            f"({pinned['num_grads_within_5pct']}/{len(pinned['gradient_comparisons'])} <= 5%)",
            "",
            "| Parameter | Shape | Ref L2 | TT Pinned L2 | Rel L2 | <= 5% |",
            "| --- | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    for row in pinned["gradient_comparisons"]:
        md_lines.append(
            f"| `{row['parameter']}` | `{row['shape']}` | {row['ref_l2']:.6e} | "
            f"{row['tt_l2']:.6e} | {row['rel_l2']:.4%} | {row['within_5pct']} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Full 24-Layer E2E with Free Routing & MoE Flip Attribution (BF16)",
            "",
            f"- Loss (upstream FSDP2): `{report['loss_ref']:.6f}`",
            f"- Loss (TorchTurbo FSDP2, free routing): `{report['loss_torchturbo']:.6f}`",
            f"- Loss relative error: `{report['loss_rel_err']:.6%}` (threshold <= 1%: `{report['loss_within_1pct']}`)",
            f"- Max / median gradient relative L2 error: `{report['max_grad_rel_l2']:.4%}` / "
            f"`{report['median_grad_rel_l2']:.4%}`",
            f"- MoE discrete top-k flip rate across {flips['num_moe_layers']} MoE layers: "
            f"mean token flip=`{flips['mean_token_flip_rate']:.2%}`, "
            f"max token flip=`{flips['max_token_flip_rate']:.2%}` (layer {flips['max_flip_layer']}), "
            f"mean slot mismatch=`{flips['mean_slot_mismatch_rate']:.2%}`",
            "",
            "| MoE Layer | Flipped Tokens | Token Flip Rate | Slot Mismatch Rate |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in flips["per_layer"]:
        md_lines.append(
            f"| L{row['layer_index']} | {row['num_flipped_tokens']}/{row['num_tokens']} | "
            f"{row['token_flip_rate']:.2%} | {row['slot_mismatch_rate']:.2%} |"
        )

    md_lines.extend(
        [
            "",
            "| Parameter | Shape | Ref L2 | TT Free L2 | Rel L2 | <= 5% |",
            "| --- | --- | ---: | ---: | ---: | :---: |",
        ]
    )
    for row in report["gradient_comparisons"]:
        md_lines.append(
            f"| `{row['parameter']}` | `{row['shape']}` | {row['ref_l2']:.6e} | "
            f"{row['tt_l2']:.6e} | {row['rel_l2']:.4%} | {row['within_5pct']} |"
        )
    return "\n".join(md_lines) + "\n"


def _write_json_report(path: Path, payload: Mapping[str, Any]) -> str:
    """Serialize and write a strict finite-only JSON report."""
    text = json.dumps(
        payload,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
        default=_json_default,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return text


def _broadcast_rank0_payload(
    payload: dict[str, Any] | None,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Broadcast a rank-0 control payload across all ranks so failures propagate cleanly."""
    holder: list[Any] = [payload]
    dist.broadcast_object_list(holder, src=0, device=device)
    result = holder[0]
    if not isinstance(result, dict) or "ok" not in result:
        raise RuntimeError("Received malformed rank-0 broadcast payload.")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Run CPU template/packing preflight or distributed CUDA alignment verification.

    Args:
        argv: Optional command-line arguments excluding the program name.

    Raises:
        RuntimeError: If preflight, distributed execution, report writing, or
            alignment acceptance fails.
    """
    args = parse_args(argv)
    out_dir = Path(args.output_dir)

    if args.check_template_only:
        world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size_env > 1:
            raise RuntimeError(
                f"--check-template-only requires a single process, got WORLD_SIZE={world_size_env}."
            )
        cfg_report = check_config_and_weights(args.model)
        batch_report = select_fixed_batch(
            args.model,
            args.dataset,
            seq_len=args.seq_len,
            min_len=args.min_len,
            sample_index=args.sample_index,
        )
        validate_preflight(cfg_report, batch_report)
        summary = {
            "provenance": _collect_provenance(),
            "config_audit": cfg_report,
            "template_audit": {
                k: v for k, v in batch_report.items() if k not in ("input_ids", "labels")
            },
        }
        text = _write_json_report(out_dir / "template_audit.json", summary)
        print(text, flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Distributed CUDA alignment requires CUDA.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    backend = "cuda:nccl,cpu:gloo" if args.cpu_offload == "full" else "nccl"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        preflight_payload: dict[str, Any] | None = None
        if rank == 0:
            try:
                cfg_report = check_config_and_weights(args.model)
                batch_report = select_fixed_batch(
                    args.model,
                    args.dataset,
                    seq_len=args.seq_len,
                    min_len=args.min_len,
                    sample_index=args.sample_index,
                )
                validate_preflight(cfg_report, batch_report)
                preflight_payload = {
                    "ok": True,
                    "cfg_report": cfg_report,
                    "batch_report": batch_report,
                }
            except Exception as exc:
                preflight_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        preflight_payload = _broadcast_rank0_payload(preflight_payload, device=device)
        if not preflight_payload["ok"]:
            raise RuntimeError(f"Alignment preflight failed: {preflight_payload['error']}")

        cfg_report = preflight_payload["cfg_report"]
        batch_report = preflight_payload["batch_report"]
        input_ids: list[int] = batch_report["input_ids"]
        labels: list[int] = batch_report["labels"]
        moe_layer_idx = 1
        target_names = _selected_target_names(layer_moe=moe_layer_idx)
        expected_e2e = _expected_e2e_names(moe_layer_idx=moe_layer_idx)
        num_experts = int(cfg_report["num_experts"])

        # Run upstream HF FSDP2 first before TorchTurbo patches transformers globals.
        ref_res = _run_upstream_fsdp2_path(
            args, input_ids, labels, target_names, moe_layer_idx=moe_layer_idx
        )
        tt_res = _run_torchturbo_path(
            args,
            input_ids,
            labels,
            target_names,
            saved_inputs=ref_res["saved_inputs"],
            saved_topk=ref_res["saved_topk"],
            saved_topk_weights=ref_res["saved_topk_weights"],
            grad_outputs=ref_res["grad_outputs"],
            moe_layer_idx=moe_layer_idx,
        )

        final_payload: dict[str, Any] | None = None
        if rank == 0:
            try:
                loss_ref = ref_res["loss"]
                loss_tt_free = tt_res["loss_free"]
                loss_rel_err_free = abs(loss_tt_free - loss_ref) / (abs(loss_ref) + EPS)
                free_grad_rows, free_max_grad, free_coverage = _compute_grad_report(
                    tt_res["grads_free"],
                    ref_res["grads"],
                    expected_names=expected_e2e,
                )
                free_median_grad = statistics.median(r["rel_l2"] for r in free_grad_rows)

                loss_tt_pinned = tt_res["loss_pinned"]
                loss_rel_err_pinned = abs(loss_tt_pinned - loss_ref) / (abs(loss_ref) + EPS)
                pinned_grad_rows, pinned_max_grad, pinned_coverage = _compute_grad_report(
                    tt_res["grads_pinned"],
                    ref_res["grads"],
                    expected_names=expected_e2e,
                )
                pinned_median_grad = statistics.median(r["rel_l2"] for r in pinned_grad_rows)

                flip_rows: list[dict[str, Any]] = []
                for layer_idx in sorted(ref_res["saved_topk"]):
                    stats = _compute_routing_flip_stats(
                        ref_res["saved_topk"][layer_idx],
                        tt_res["free_topk"][layer_idx],
                        num_experts=num_experts,
                    )
                    flip_rows.append({"layer_index": layer_idx, **stats})
                max_flip_row = max(flip_rows, key=lambda r: r["token_flip_rate"])
                flip_summary = {
                    "num_moe_layers": len(flip_rows),
                    "mean_token_flip_rate": statistics.mean(
                        r["token_flip_rate"] for r in flip_rows
                    ),
                    "max_token_flip_rate": max_flip_row["token_flip_rate"],
                    "max_flip_layer": max_flip_row["layer_index"],
                    "mean_slot_mismatch_rate": statistics.mean(
                        r["slot_mismatch_rate"] for r in flip_rows
                    ),
                    "per_layer": flip_rows,
                }

                isolated_reports: list[dict[str, Any]] = []
                for layer_idx, layer_type in ISOLATED_LAYERS:
                    ref_iso = ref_res["isolated"][layer_idx]
                    tt_iso = tt_res["isolated"][layer_idx]
                    iso_expected = ref_res["expected_isolated_names"][layer_idx]
                    iso_rows, iso_max, iso_coverage = _compute_grad_report(
                        tt_iso["tensors"],
                        ref_iso["tensors"],
                        expected_names=iso_expected,
                    )
                    row_map = {r["parameter"]: r for r in iso_rows}
                    param_rows = [
                        r
                        for r in iso_rows
                        if r["parameter"] not in ("layer_output", "layer_input_grad")
                    ]
                    iso_flip = None
                    if ref_iso["topk"] is not None and tt_iso["topk"] is not None:
                        iso_flip = _compute_routing_flip_stats(
                            ref_iso["topk"],
                            tt_iso["topk"],
                            num_experts=num_experts,
                        )
                    isolated_reports.append(
                        {
                            "layer_index": layer_idx,
                            "layer_type": layer_type,
                            "output_rel_l2": row_map["layer_output"]["rel_l2"],
                            "input_grad_rel_l2": row_map["layer_input_grad"]["rel_l2"],
                            "max_grad_rel_l2": max(r["rel_l2"] for r in param_rows),
                            "median_grad_rel_l2": statistics.median(
                                r["rel_l2"] for r in param_rows
                            ),
                            "max_overall_rel_l2": iso_max,
                            "all_within_5pct": iso_max <= 0.05,
                            "grad_coverage": iso_coverage,
                            "num_zero_grad_experts": ref_iso["num_zero_grad_experts"],
                            "routing_flip_stats": iso_flip,
                            "comparisons": iso_rows,
                        }
                    )

                provenance = _collect_provenance()
                report: dict[str, Any] = {
                    "provenance": provenance,
                    "torchturbo_commit": provenance["git_head"] or "unknown",
                    "world_size": world_size,
                    "gpu_name": torch.cuda.get_device_name(local_rank),
                    "gpu_memory_gib": round(
                        torch.cuda.get_device_properties(local_rank).total_memory / (1024**3), 2
                    ),
                    "torch_version": provenance["torch_version"],
                    "cuda_version": provenance["cuda_version"],
                    "tt_config": str(args.tt_config),
                    "effective_engine_config": tt_res["effective_engine_config"],
                    "resolved_ops": tt_res["resolved_ops"],
                    "seed": args.seed,
                    "loss_chunk_enabled": not args.no_loss_chunk,
                    "loss_chunk_size": args.loss_chunk_size,
                    "ep_size": args.ep_size,
                    "cpu_offload": args.cpu_offload,
                    "mtp_enabled": False,
                    "moe_aux_loss_coeff": 0.0,
                    "moe_z_loss_coeff": 0.0,
                    "config_audit": cfg_report,
                    "template_audit": {
                        k: v for k, v in batch_report.items() if k not in ("input_ids", "labels")
                    },
                    "loss_ref": loss_ref,
                    "loss_torchturbo": loss_tt_free,
                    "loss_rel_err": loss_rel_err_free,
                    "loss_within_1pct": loss_rel_err_free <= 0.01,
                    "max_grad_rel_l2": free_max_grad,
                    "median_grad_rel_l2": free_median_grad,
                    "all_grads_within_5pct": free_max_grad <= 0.05,
                    "grad_coverage": free_coverage,
                    "num_zero_grad_experts": ref_res["num_zero_grad_experts"],
                    "gradient_comparisons": free_grad_rows,
                    "free_routing_flip_summary": flip_summary,
                    "pinned_routing_e2e": {
                        "loss_torchturbo": loss_tt_pinned,
                        "loss_rel_err": loss_rel_err_pinned,
                        "loss_within_1pct": loss_rel_err_pinned <= 0.01,
                        "max_grad_rel_l2": pinned_max_grad,
                        "median_grad_rel_l2": pinned_median_grad,
                        "num_grads_within_5pct": sum(
                            1 for r in pinned_grad_rows if r["within_5pct"]
                        ),
                        "all_grads_within_5pct": pinned_max_grad <= 0.05,
                        "grad_coverage": pinned_coverage,
                        "pinned_layers_hit": tt_res["pinned_layers_hit"],
                        "all_moe_layers_pinned": tt_res["all_moe_layers_pinned"],
                        "max_pinned_prob_abs_diff": tt_res["max_pinned_prob_abs_diff"],
                        "gradient_comparisons": pinned_grad_rows,
                    },
                    "isolated_layers": isolated_reports,
                }
                passed, reasons = evaluate_alignment_acceptance(report)
                report["acceptance"] = {"passed": passed, "reasons": reasons}

                _write_json_report(out_dir / "alignment_report.json", report)
                md_text = _format_alignment_markdown(report)
                (out_dir / "alignment_report.md").write_text(md_text, encoding="utf-8")
                print(md_text, flush=True)
                final_payload = {"ok": True, "passed": passed, "reasons": reasons}
            except Exception as exc:
                final_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        final_payload = _broadcast_rank0_payload(final_payload, device=device)
        if not final_payload["ok"]:
            raise RuntimeError(f"Alignment report generation failed: {final_payload['error']}")
        if not final_payload["passed"]:
            reason_lines = "\n".join(f"- {reason}" for reason in final_payload["reasons"])
            raise RuntimeError(
                "CUDA alignment acceptance failed:\n" + reason_lines
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
