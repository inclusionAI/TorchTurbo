"""Deterministic CPU checkpoint generation for integration tests."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

INDEX_FILENAME = "model.safetensors.index.json"


class CheckpointGenerator:
    """Build unsharded Hugging Face checkpoints on CPU using TorchTurbo model initialization."""

    def generate(
        self,
        model_args: dict[str, Any],
        tokenizer_dir: Path,
        engine_config_path: Path,
        output_dir: Path,
        seed: int,
    ) -> Path:
        """Initialize a small model on CPU and save an HF checkpoint to ``output_dir``.

        Args:
            model_args: Model architecture parameters from ``MODEL_ARGS``.
            tokenizer_dir: Directory containing tokenizer and processor asset files.
            engine_config_path: Path to the ``tt_config.yaml`` file consumed by training.
            output_dir: Directory where weights, index, config, and tokenizer are written.
            seed: Random seed for deterministic parameter initialization.

        Returns:
            Path to ``output_dir``.
        """
        from torchturbo.engine.args import TorchTurboArgs
        from torchturbo.engine.config import build_from_args

        if "model_type" not in model_args:
            raise ValueError("MODEL_ARGS.model_type is required for checkpoint generation")

        model_cls = self._resolve_model_class(model_args["model_type"])
        config = self._build_model_config(model_cls.config_class, model_args, tokenizer_dir)
        engine_config = build_from_args(TorchTurboArgs(config_path=str(engine_config_path)))
        model = self._init_cpu_model(model_cls, config, engine_config, seed)
        self._save_hf_checkpoint(model, tokenizer_dir, output_dir)

        num_params = sum(param.numel() for param in model.parameters())
        print(f"Initialized {num_params:,} parameters: {output_dir}", flush=True)
        return output_dir

    def _resolve_model_class(self, model_type: str) -> type:
        """Look up the registered TorchTurbo model class for ``model_type``."""
        from torchturbo.models.registry import get_model

        model_cls = get_model(model_type)
        if model_cls is None:
            raise NotImplementedError(
                f"No TorchTurbo model registered for model_type {model_type!r}"
            )
        return model_cls

    def _build_model_config(
        self,
        config_cls: type,
        model_args: dict[str, Any],
        tokenizer_dir: Path,
    ) -> Any:
        """Build ``config_cls`` with vocabulary size and special tokens aligned to the tokenizer."""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        config_kwargs = copy.deepcopy(model_args)
        config_kwargs.pop("model_type", None)

        # Vision-language configs store language model vocabulary settings in text_config.
        token_config = (
            config_kwargs["text_config"]
            if isinstance(config_kwargs.get("text_config"), dict)
            else config_kwargs
        )
        min_vocab_size = max(tokenizer.get_vocab().values()) + 1
        token_config.setdefault("vocab_size", min_vocab_size)
        if token_config["vocab_size"] < min_vocab_size:
            raise ValueError(
                f"vocab_size ({token_config['vocab_size']}) must be at least {min_vocab_size}"
            )

        for field_name, token_id in (
            ("pad_token_id", tokenizer.pad_token_id),
            ("eos_token_id", tokenizer.eos_token_id),
            ("bos_token_id", tokenizer.bos_token_id),
        ):
            if field_name in token_config and token_config[field_name] != token_id:
                raise ValueError(
                    f"MODEL_ARGS.{field_name} ({token_config[field_name]}) does not "
                    f"match tokenizer ({token_id})"
                )
            token_config.setdefault(field_name, token_id)

        return config_cls(**config_kwargs)

    def _init_cpu_model(
        self,
        model_cls: type,
        config: Any,
        engine_config: Any,
        seed: int,
    ) -> nn.Module:
        """Instantiate ``model_cls`` on CPU inside ``TurboModel.init_context``.

        Using ``init_context`` matches the training engine's parameter dtype and MTP
        layer stripping rules while allocating materialized unsharded CPU parameters.
        """
        import torch

        torch.manual_seed(seed)
        with (
            model_cls.init_context(config, engine_config=engine_config),
            torch.device("cpu"),
        ):
            model = model_cls._from_config(config)

        for name, parameter in model.named_parameters():
            if not torch.isfinite(parameter).all():
                raise ValueError(f"Non-finite initialized parameter: {name}")
        return model

    def _save_hf_checkpoint(
        self,
        model: nn.Module,
        tokenizer_dir: Path,
        output_dir: Path,
    ) -> Path:
        """Save model weights, copy tokenizer assets, and generate a safetensors index if absent."""
        from safetensors import safe_open

        output_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(
            output_dir,
            safe_serialization=True,
            save_original_format=False,
        )
        shutil.copytree(tokenizer_dir, output_dir, dirs_exist_ok=True)

        # TorchTurbo weight loading requires model.safetensors.index.json, which
        # save_pretrained skips when the model fits into a single safetensors file.
        index_path = output_dir / INDEX_FILENAME
        if not index_path.exists():
            weight_file = output_dir / "model.safetensors"
            with safe_open(weight_file, framework="pt", device="cpu") as weights:
                keys = list(weights.keys())
                weight_map = {key: weight_file.name for key in keys}
                total_size = sum(
                    weights.get_tensor(key).numel()
                    * weights.get_tensor(key).element_size()
                    for key in keys
                )
            index_payload = {
                "metadata": {"total_size": total_size},
                "weight_map": weight_map,
            }
            index_path.write_text(
                json.dumps(index_payload, indent=2) + "\n",
                encoding="utf-8",
            )
        return output_dir
