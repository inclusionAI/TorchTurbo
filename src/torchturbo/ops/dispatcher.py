from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import torch
import torch.distributed as dist

from torchturbo.logging import get_logger
from torchturbo.runtime import DeviceRuntime, TurboDevice

from .base import OpImpl, OpImplKind, OpPolicy, OpSpec
from .moe import (
    HybridEPHandle,
    MegaMoEContext,
    MoEPermutation,
    VirtualExpertPlannerWorkspace,
    get_expert_indices,
)
from .packed_params import get_packed_params
from .plugins import OpPluginSpec
from .providers import iter_provider_modules
from .registry import OpRegistry

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _Candidate:
    impl: OpImpl
    spec: OpSpec
    fallback: bool


class OpDispatcher:
    def __init__(
        self,
        *,
        device_runtime: DeviceRuntime,
        registry: OpRegistry,
        default_policy: OpPolicy = OpPolicy.AUTO,
        overrides: Mapping[str, str] | None = None,
        plugin_specs: list[OpPluginSpec] | None = None,
    ) -> None:
        """Initialize operator selection for a device.

        Args:
            device_runtime: Runtime used to select compatible implementations.
            registry: Global operator metadata. Additional implementations are
                registered in this same registry, alongside built-in providers.
            default_policy: Implementation category used for automatic selection.
            overrides: Explicit implementation names keyed by logical op name.
            plugin_specs: Plugin declarations whose bindings are built and
                registered alongside built-in implementations. Duplicate names
                and operator names shadowing dispatcher APIs are rejected.

        Raises:
            ValueError: Implementation names collide or operator names shadow
                the dispatcher's control API.
        """
        if not isinstance(default_policy, OpPolicy):
            raise TypeError("default_policy must be an OpPolicy.")
        self.registry = registry
        self._device_runtime = device_runtime
        self._default_policy = default_policy
        self._overrides = dict(overrides or {})
        if any(
            not isinstance(op_name, str) or not isinstance(impl_name, str)
            for op_name, impl_name in self._overrides.items()
        ):
            raise TypeError(
                "overrides must map op names to implementation names."
            )
        self._impls: dict[str, OpImpl] = {}
        self._impl_classes: dict[str, type[OpImpl]] = {}
        self._candidate_impl_cache: dict[
            tuple[str, str, str | None], _Candidate
        ] = {}
        self._unresolved_ops: dict[str, str] = {}
        self._configure(plugin_specs if plugin_specs is not None else [])

    @property
    def device_runtime(self) -> DeviceRuntime:
        return self._device_runtime

    @property
    def default_policy(self) -> OpPolicy:
        return self._default_policy

    @property
    def overrides(self) -> dict[str, str]:
        return dict(self._overrides)

    def _index_impl_module(
        self,
        module: ModuleType,
        impl_classes: dict[str, type[OpImpl]],
    ) -> None:
        for value in module.__dict__.values():
            if not isinstance(value, type):
                continue
            if value.__module__ != module.__name__:
                continue
            if not issubclass(value, OpImpl) or value is OpImpl:
                continue

            try:
                spec = value.op_spec()
            except RuntimeError:
                continue

            existing = impl_classes.get(spec.impl_name)
            if existing is not None and existing is not value:
                raise ValueError(
                    f"Op implementation {spec.impl_name!r} is defined by both "
                    f"{existing.__module__}.{existing.__qualname__} and "
                    f"{value.__module__}.{value.__qualname__}."
                )
            impl_classes[spec.impl_name] = value

    def _collect_provider_impl_sources(
        self, device: TurboDevice
    ) -> dict[str, type[OpImpl]]:
        """Build the provider source selected by this dispatcher's registry.

        Provider modules register metadata during discovery. A custom registry
        may intentionally expose only a subset of those implementations.
        """
        impl_classes: dict[str, type[OpImpl]] = {}
        for module_name in iter_provider_modules(device):
            module = importlib.import_module(module_name)
            self._index_impl_module(module, impl_classes)
        return {
            spec.impl_name: impl_classes[spec.impl_name]
            for spec in self.registry.list()
            if spec.impl_name in impl_classes
        }

    def _load_impl_classes(
        self, *sources: Mapping[str, type[OpImpl]]
    ) -> dict[str, type[OpImpl]]:
        """Check shared naming constraints and merge peer implementation sources.

        Each source owns discovery and source-specific validation. Operator names
        and cross-source duplicates are checked here regardless of source kind,
        including implementations whose metadata is already registered.
        """
        registered_specs = {spec.impl_name: spec for spec in self.registry.list()}
        reserved_names = {name for name in vars(self) if not name.startswith("_")}
        # get_impl accepts an impl override to look up an operator.
        reserved_names.add("get_impl")
        for name, member in inspect.getmembers(type(self)):
            if name.startswith("_"):
                continue
            # Public operator facades expose the dispatcher-reserved impl keyword.
            if inspect.isfunction(member) and "impl" in inspect.signature(member).parameters:
                continue
            reserved_names.add(name)
        impl_classes: dict[str, type[OpImpl]] = {}
        for source in sources:
            for impl_name, impl_cls in source.items():
                if impl_name in impl_classes:
                    raise ValueError(f"Duplicate op implementation {impl_name!r}.")
                spec = registered_specs.get(impl_name)
                if spec is None:
                    spec = impl_cls.op_spec()
                if spec.op_name in reserved_names:
                    raise ValueError(
                        f"Op implementation op_name {spec.op_name!r} "
                        "conflicts with the dispatcher API."
                    )
                impl_classes[impl_name] = impl_cls

        return impl_classes

    def _configure(self, plugin_specs: list[OpPluginSpec]) -> None:
        device = self._device_runtime.turbo_device

        impl_sources = [self._collect_provider_impl_sources(device)]
        plugin_names: set[str] = set()
        for plugin in plugin_specs:
            if plugin.name in plugin_names:
                raise ValueError(f"Duplicate operator plugin ID {plugin.name!r}.")
            plugin_names.add(plugin.name)
            impl_sources.append(plugin.register_impls(registry=self.registry))
        self._impl_classes = self._load_impl_classes(*impl_sources)
        specs = self.registry.list(
            spec_filter=lambda spec: not spec.devices or device in spec.devices
        )
        op_names = {spec.op_name for spec in specs}
        op_names.update(self._overrides)
        for op_name in sorted(op_names):
            override = self._overrides.get(op_name)
            try:
                self._candidate_impl(op_name, device, impl=override)
            except RuntimeError as exc:
                if override is not None:
                    raise RuntimeError(
                        f"Invalid override for op {op_name!r}: "
                        f"{override!r}. {exc}"
                    ) from exc
                self._unresolved_ops[op_name] = str(exc)

    def _candidate_key(
        self,
        op_name: str,
        device: TurboDevice,
        impl: str | None,
    ) -> tuple[str, str, str | None]:
        return (op_name, device.value, impl)

    def _candidate_impl(
        self,
        op_name: str,
        device: TurboDevice,
        impl: str | None = None,
    ) -> OpImpl:
        key = self._candidate_key(op_name, device, impl)
        cached = self._candidate_impl_cache.get(key)
        if cached is not None:
            return cached.impl

        if impl is not None:
            spec = self.registry.get_by_impl_name(impl)
            if spec.op_name != op_name:
                raise RuntimeError(
                    f"Implementation {impl!r} is registered for op "
                    f"{spec.op_name!r}, not {op_name!r}."
                )
            if spec.devices and device not in spec.devices:
                raise RuntimeError(
                    f"Implementation {impl!r} for op {op_name!r} does not support "
                    f"device={device.value}."
                )
            specs = [spec]
        else:
            def matches(spec: OpSpec) -> bool:
                if spec.op_name != op_name:
                    return False
                if spec.devices and device not in spec.devices:
                    return False
                if self._default_policy == OpPolicy.NATIVE:
                    return spec.kind == OpImplKind.NATIVE
                if self._default_policy == OpPolicy.CUSTOM:
                    return spec.kind == OpImplKind.CUSTOM
                return True

            specs = self.registry.list(spec_filter=matches)

        unavailable: list[str] = []
        for spec in specs:
            impl_obj = self._load_impl(spec)
            if not impl_obj.available():
                unavailable.append(spec.impl_name)
                continue
            self._candidate_impl_cache[key] = _Candidate(
                impl=impl_obj,
                spec=spec,
                fallback=bool(unavailable),
            )
            return impl_obj

        detail_msg = f" (unavailable={unavailable})" if unavailable else ""
        selected_policy = (
            f"policy={self._default_policy.value}"
            if impl is None
            else f"impl={impl}"
        )
        raise RuntimeError(
            f"No implementation for op={op_name!r}, device={device.value}, "
            f"{selected_policy}{detail_msg}."
        )

    def _load_impl(self, spec: OpSpec) -> OpImpl:
        impl = self._impls.get(spec.impl_name)
        if impl is not None:
            return impl

        impl_cls = self._impl_classes.get(spec.impl_name)
        if impl_cls is None:
            raise RuntimeError(
                f"No OpImpl class registered for impl_name {spec.impl_name!r}."
            )
        impl = impl_cls()
        impl._device_runtime = self._device_runtime
        self._impls[spec.impl_name] = impl
        return impl

    def get_impl(self, op_name: str, *, impl: str | None = None) -> OpImpl:
        """Resolve an implementation using this dispatcher's policy and overrides."""
        if impl is None:
            impl = self._overrides.get(op_name)
        return self._candidate_impl(op_name, self._device_runtime.turbo_device, impl=impl)

    def log_ops_selection(self) -> None:
        """Log the selected ops for this dispatcher."""
        selected_candidates = {
            op_name: candidate
            for (op_name, _, impl_name), candidate in self._candidate_impl_cache.items()
            if impl_name == self._overrides.get(op_name)
        }
        op_names = sorted(set(selected_candidates) | set(self._unresolved_ops))
        rows: list[tuple[str, str, str, str, str]] = []
        for op_name in op_names:
            candidate = selected_candidates.get(op_name)
            if candidate is None:
                rows.append((op_name, "-", "-", "-", "unavailable"))
                continue

            if op_name in self._overrides:
                status = "overridden"
            else:
                status = "fallback" if candidate.fallback else "selected"

            rows.append(
                (
                    op_name,
                    candidate.spec.impl_name,
                    candidate.spec.kind.value,
                    str(candidate.spec.priority),
                    status,
                )
            )

        if not rows:
            rows.append(("<no registered ops>", "-", "-", "-", "-"))

        headers = ("Op", "Implementation", "Kind", "Priority", "Status")
        widths = [
            max(len(header), *(len(row[index]) for row in rows)) + 2
            for index, header in enumerate(headers)
        ]
        header = " ".join(
            f"{column:<{width}}" for column, width in zip(headers, widths)
        ).rstrip()
        separator = "-" * len(header)
        lines = [separator, header, separator]
        lines.extend(
            " ".join(
                f"{value:<{width}}" for value, width in zip(row, widths)
            ).rstrip()
            for row in rows
        )
        lines.append(separator)

        unavailable = [
            f"  {op_name}: {self._unresolved_ops[op_name]}"
            for op_name in op_names
            if op_name in self._unresolved_ops
        ]
        if unavailable:
            lines.extend(["", "Unavailable details:", *unavailable])

        logger.info_rank0(
            "TorchTurbo ops selection (device=%s, policy=%s):\n%s",
            self._device_runtime.device.type,
            self._default_policy.value,
            "\n".join(lines),
        )

    def _dispatch(
        self,
        op_name: str,
        *args: Any,
        impl: str | None = None,
        **kwargs: Any,
    ):
        impl_obj = self.get_impl(op_name, impl=impl)
        return impl_obj(*args, **kwargs)

    def rms_norm(
        self,
        hidden_states,
        weight,
        eps,
        *,
        impl: str | None = None,
    ):
        return self._dispatch(
            "rms_norm",
            hidden_states,
            weight,
            eps,
            impl=impl,
        )

    def grouped_rms_norm(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        group_size: int | None = None,
        zero_centered_weight: bool = False,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Normalize channel groups and scale in FP32 before casting back."""
        return self._dispatch(
            "grouped_rms_norm", hidden_states, weight, eps,
            group_size=group_size, zero_centered_weight=zero_centered_weight,
            impl=impl,
        )

    def grouped_matmul(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | tuple[torch.Tensor, ...],
        group_list,
        *,
        trans_b: bool = False,
        impl: str | None = None,
    ):
        """Multiply expert-ordered tokens by one or more banks of expert weights."""
        return self._dispatch(
            "grouped_matmul",
            x,
            weight,
            group_list,
            trans_b=trans_b,
            impl=impl,
        )

    def matmul_add(
        self,
        accumulator,
        lhs,
        rhs,
        *,
        transpose_lhs: bool = False,
        impl: str | None = None,
    ):
        return self._dispatch(
            "matmul_add",
            accumulator,
            lhs,
            rhs,
            transpose_lhs=transpose_lhs,
            impl=impl,
        )

    def grouped_matmul_add(
        self,
        accumulator: torch.Tensor,
        x: torch.Tensor,
        dy: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        impl: str | None = None,
    ) -> None:
        """Add each expert's X.T @ dY to its accumulator slice in place."""
        self._dispatch("grouped_matmul_add", accumulator, x, dy, tokens_per_expert, impl=impl)

    def gated_activation(
        self,
        x,
        *,
        activation_func,
        limit: float = 0.0,
        clamp_gate_after_activation: bool = False,
        impl: str | None = None,
    ):
        return self._dispatch(
            "gated_activation",
            x,
            activation_func=activation_func,
            limit=limit,
            clamp_gate_after_activation=clamp_gate_after_activation,
            impl=impl,
        )

    def swiglu(
        self,
        x,
        *,
        impl: str | None = None,
    ):
        return self._dispatch(
            "swiglu",
            x,
            impl=impl,
        )

    def gated_delta_rule(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        initial_state=None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        packed_params=None,
        save_backward_intermediates: bool | None = None,
        impl: str | None = None,
    ):
        if cu_seqlens is not None:
            if packed_params is not None:
                raise ValueError("pass either cu_seqlens or packed_params, not both")
            packed_params = get_packed_params(cu_seqlens, q.size(1), device=q.device)
        return self._dispatch(
            "gated_delta_rule",
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            packed_params=packed_params,
            save_backward_intermediates=save_backward_intermediates,
            impl=impl,
        )

    def kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = True,
        use_gate_in_kernel: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run KDA on [B,T,C] Q/K/V inputs and return [B,T,H,Dv]."""
        return self._dispatch(
            "kda",
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            impl=impl,
        )

    def causal_conv1d(
        self,
        x,
        weight,
        bias=None,
        *,
        activation=None,
        initial_state=None,
        output_final_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        packed_params=None,
        impl: str | None = None,
    ):
        if cu_seqlens is not None:
            if packed_params is not None:
                raise ValueError("pass either cu_seqlens or packed_params, not both")
            packed_params = get_packed_params(cu_seqlens, x.size(1), device=x.device)
        return self._dispatch(
            "causal_conv1d",
            x,
            weight,
            bias,
            activation=activation,
            initial_state=initial_state,
            output_final_state=output_final_state,
            packed_params=packed_params,
            impl=impl,
        )

    def qsa_indexer(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        topk: int,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Select global packed KV rows with -1 for unused slots."""
        return self._dispatch(
            "qsa_indexer", query, keys, cu_seq_lens, query_offset=query_offset,
            block_size=block_size, topk=topk, impl=impl,
        )

    def qsa_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_ids: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        dropout: float = 0.0,
        softmax_scale: float | None = None,
        target_dtype: torch.dtype | None = None,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Attend to selected packed KV rows in BSND layout."""
        return self._dispatch(
            "qsa_attention", query, key, value, token_ids, cu_seq_lens,
            query_offset=query_offset, block_size=block_size, dropout=dropout,
            softmax_scale=softmax_scale, target_dtype=target_dtype, impl=impl,
        )

    def mhc_pre_sinkhorn_premix(
        self, x: torch.Tensor, phi: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor,
        premix: torch.Tensor, hc_eps: float, norm_eps: float, *, impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the collapsed input, post weights, flattened mixing matrix and next premix."""
        return self._dispatch(
            "mhc_pre_sinkhorn_premix", x, phi, alpha, bias, premix, hc_eps, norm_eps, impl=impl,
        )

    def mhc_post(
        self, residual: torch.Tensor, comb: torch.Tensor, x: torch.Tensor, post: torch.Tensor,
        *, impl: str | None = None,
    ) -> torch.Tensor:
        """Combine the residual streams and sublayer output using the square mixing matrix."""
        return self._dispatch("mhc_post", residual, comb, x, post, impl=impl)

    def csa2_compressor(
        self, x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor,
        boundaries: torch.Tensor, num_blocks: int, head_dim: int, *, impl: str | None = None,
    ) -> torch.Tensor:
        """Pool complete token pairs within each packed sample before RMSNorm and RoPE."""
        return self._dispatch(
            "csa2_compressor", x, wkv, wgate, boundaries, num_blocks, head_dim, impl=impl,
        )

    def sparse_flash_mla(
        self,
        query,
        ori_kv,
        cmp_kv,
        cmp_sparse_indices,
        cmp_residual_kv,
        sinks,
        softmax_scale,
        cmp_ratio,
        ori_win_left,
        ori_win_right,
        *,
        cu_seq_lens_q=None,
        cu_seq_lens_ori_kv=None,
        cu_seq_lens_cmp_kv=None,
        impl: str | None = None,
    ):
        return self._dispatch(
            "sparse_flash_mla",
            query,
            ori_kv,
            cmp_kv,
            cmp_sparse_indices,
            cmp_residual_kv,
            sinks,
            softmax_scale,
            cmp_ratio,
            ori_win_left,
            ori_win_right,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_ori_kv=cu_seq_lens_ori_kv,
            cu_seq_lens_cmp_kv=cu_seq_lens_cmp_kv,
            impl=impl,
        )

    def lightning_indexer(self, *args, impl: str | None = None, **kwargs):
        return self._dispatch("lightning_indexer", *args, impl=impl, **kwargs)

    def lightning_indexer_metadata(
        self, *args, impl: str | None = None, **kwargs
    ):
        return self._dispatch(
            "lightning_indexer_metadata", *args, impl=impl, **kwargs
        )

    def lightning_indexer_v2(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        candidate_topk_blocks: int | None = None, candidate_block_size: int = 8,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return sample-local key indices and an optional candidate pool.

        The pool is an int32 tensor of shape [T, 1, candidate_topk_blocks].
        Each row holds sample-local block IDs for compressed keys in unspecified
        order, with -1 for unused slots. Use the same candidate_block_size and
        cmp_ratio when passing it to sparse_lightning_indexer.
        """
        return self._dispatch(
            "lightning_indexer_v2", query, key, weights, topk,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            cmp_residual_k=cmp_residual_k, cmp_ratio=cmp_ratio,
            candidate_topk_blocks=candidate_topk_blocks, candidate_block_size=candidate_block_size,
            impl=impl,
        )

    def sparse_lightning_indexer(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int,
        candidates: torch.Tensor, *, candidate_block_size: int,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int, impl: str | None = None,
    ) -> torch.Tensor:
        """Select sample-local key indices from a lightning_indexer_v2 pool.

        Candidates are sample-local compressed-key block IDs in an int32 tensor
        of shape [T, 1, candidate_topk_blocks], in any order, with -1 for unused
        slots. The candidate_block_size and cmp_ratio must match the producer.
        """
        return self._dispatch(
            "sparse_lightning_indexer", query, key, weights, topk, candidates,
            candidate_block_size=candidate_block_size,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            cmp_residual_k=cmp_residual_k, cmp_ratio=cmp_ratio, impl=impl,
        )

    def sli_kl_loss(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        selected: torch.Tensor, target: torch.Tensor, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        max_seqlen_q: int, max_seqlen_k: int, impl: str | None = None,
    ) -> torch.Tensor:
        """Sum the Indexer KL over packed queries with targets in selected key order."""
        return self._dispatch(
            "sli_kl_loss", query, key, weights, selected, target,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            cmp_residual_k=cmp_residual_k, cmp_ratio=cmp_ratio,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, impl=impl,
        )

    def mega_moe(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor],
        context: MegaMoEContext,
        expert_indices: torch.Tensor,
        training: bool = True,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Dispatch top-k routing weights and their corresponding expert IDs."""
        return self._dispatch(
            "mega_moe",
            hidden_states,
            probs,
            expert_weights=expert_weights,
            context=context,
            expert_indices=expert_indices,
            training=training,
            impl=impl,
        )

    def moe_permutation(
        self,
        tokens: torch.Tensor,
        routing_map: torch.Tensor | None = None,
        probs: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        expert_indices: torch.Tensor | None = None,
        *,
        impl: str | None = None,
    ) -> MoEPermutation:
        """Duplicate and group compact token assignments without weighting.

        Every source token selects the same number of distinct experts. Each
        assignment produces one output row, ordered by expert ID, then source
        token ID. Selected routes are retained even when their weight is zero.

        Args:
            tokens: Source features of shape [num_tokens, hidden_size].
            routing_map: Boolean mask [num_tokens, num_experts], or compact
                int32/int64 IDs [num_tokens, topk] on the token device.
                Each row selects the same number of distinct experts.
            probs: Optional routing weights with the same shape and slot order
                as routing_map, or as expert_indices for keyword-only compact
                input. Packing retains their dtype.
            num_out_tokens: Optional output row count, equal to num_tokens * topk.
            expert_indices: Optional cached IDs for a boolean mask, including
                shape [0, topk] for empty inputs. When routing_map is omitted,
                this argument supplies the compact IDs directly.
            impl: Optional explicit implementation name. When omitted, use
                the configured operator override or dispatch policy.

        Returns:
            MoEPermutation containing packed features, optional packed weights,
            and provider-independent row/expert indices for unpermutation.

        Raises:
            ValueError: If compact input shapes or index dtype are invalid, or
                num_out_tokens differs from the number of assignments.
        """
        dense_mask = routing_map is not None and routing_map.dtype == torch.bool
        if dense_mask:
            if routing_map.ndim != 2 or routing_map.shape[0] != tokens.shape[0]:
                raise ValueError("Routing mask must have shape [num_tokens, num_experts].")
            if probs is not None and probs.shape != routing_map.shape:
                raise ValueError("Routing mask and dense probabilities must have the same shape.")
            if expert_indices is None:
                expert_indices = get_expert_indices(routing_map)
        elif routing_map is not None:
            if expert_indices is not None:
                raise ValueError("Pass compact expert indices only once.")
            expert_indices = routing_map
        if expert_indices is None:
            raise ValueError("Permutation requires a routing map or compact expert indices.")
        if expert_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Compact expert indices must have dtype int32 or int64.")
        if expert_indices.ndim != 2 or expert_indices.shape[0] != tokens.shape[0]:
            raise ValueError("Compact expert indices must have shape [num_tokens, topk].")
        expert_indices = expert_indices.long()
        if not dense_mask and probs is not None and probs.shape != expert_indices.shape:
            raise ValueError("Compact expert indices and probabilities must have the same shape.")
        expected_tokens = expert_indices.numel()
        if num_out_tokens is not None and num_out_tokens != expected_tokens:
            raise ValueError(
                "num_out_tokens must equal num_tokens * topk; token dropping is unsupported."
            )
        if dense_mask:
            return self._dispatch(
                "moe_permutation", tokens, routing_map, probs=probs,
                num_out_tokens=expected_tokens, expert_indices=expert_indices, impl=impl,
            )
        return self._dispatch(
            "moe_permutation", tokens, expert_indices, probs=probs,
            num_out_tokens=expected_tokens, impl=impl,
        )

    def moe_unpermutation(
        self,
        permutation: MoEPermutation,
        restore_shape: torch.Size,
        probs: torch.Tensor | None = None,
        *,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Sum expert output rows back into source-token order.

        Source token i receives the sum of
        ``permutation.tokens[permutation.row_indices[i, j]]`` over all slots j.
        If probs is supplied, multiply each contribution by
        ``probs[i, permutation.expert_indices[i, j]]`` before summing.
        Permuting and immediately unpermuting without weighting therefore
        returns topk times the source features.

        Args:
            permutation: Shared operator data containing expert output features
                in the original packed row order and the corresponding inverse
                indices. It may originate from any compatible provider.
                The permutation.probs field is not used for merging.
            restore_shape: Output shape [num_tokens, hidden_size], matching
                the source-token count in row_indices and feature width in
                permutation.tokens. The caller restores any batch/sequence
                dimensions separately.
            probs: Optional dense merging weights of shape
                [num_tokens, num_experts] on the feature device. Expert IDs
                select the weight for each contribution. Omit when expert
                computation has already applied routing weights; None means
                sum the contributions without additional weighting.
            impl: Optional explicit implementation name, selected independently
                of the permutation implementation. When omitted, use the
                configured operator override or dispatch policy.

        Returns:
            Combined features with restore_shape and the dtype and device of
            permutation.tokens.
        """
        return self._dispatch(
            "moe_unpermutation",
            permutation,
            restore_shape,
            probs=probs,
            impl=impl,
        )

    def moe_sort_chunks(
        self,
        input: torch.Tensor,
        split_sizes: torch.Tensor,
        sorted_idxs: torch.Tensor,
        probs: torch.Tensor | None = None,
        *,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Reorder chunks using metadata on the input device."""
        if split_sizes.device != input.device or sorted_idxs.device != input.device:
            raise ValueError(
                "Chunk sorting requires split_sizes and sorted_idxs on the input device."
            )
        return self._dispatch(
            "moe_sort_chunks",
            input,
            split_sizes,
            sorted_idxs,
            probs=probs,
            impl=impl,
        )

    def plan_virtual_expert_routes(
        self,
        top_indices: torch.Tensor,
        *,
        workspace: VirtualExpertPlannerWorkspace,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan global virtual-expert placement and map local routes.

        Args:
            top_indices: Int32/int64 [num_tokens, topk] logical expert IDs in
                [0, num_experts).
            workspace: Caller-owned planner buffers. Its group and histogram
                shape define the EP ranks and number of logical experts.
            impl: Optional explicit implementation name.

        Returns:
            Runtime expert IDs in input top-k order and a copy table of shape
            [ep_size, num_local_experts] (-1 for unused slots).
        """
        if workspace is None:
            raise TypeError("plan_virtual_expert_routes requires a workspace")
        return self._dispatch(
            "plan_virtual_expert_routes",
            top_indices,
            workspace=workspace,
            impl=impl,
        )

    def hybrid_ep_dispatch(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor | None,
        probs: torch.Tensor,
        ep_group: dist.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        dtoh_stream: object,
        *,
        expert_indices: torch.Tensor | None = None,
        impl: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, HybridEPHandle]:
        """Permute tokens, exchange across EP, and sort by local expert.

        The native provider performs packing and chunk sorting directly in PyTorch.

        Args:
            hidden_states: Source token features of shape [num_tokens, hidden_size].
            routing_map: Boolean mask [num_tokens, num_experts], compact integer
                expert IDs [num_tokens, router_topk], or None when expert_indices
                supplies the routes. Routes are clean top-k by contract: every
                row holds exactly router_topk valid expert IDs.
            probs: Full [num_tokens, num_experts] weights for a boolean mask or
                separate expert_indices. An integer routing_map takes matching
                [num_tokens, router_topk] weights in route-slot order.
            ep_group: Expert-parallel communication group.
            num_local_experts: Number of local expert slots on each EP rank.
            router_topk: Number of experts selected per token.
            dtoh_stream: Caller-owned side stream for async device-to-host
                metadata copies before the dispatch communication.
            expert_indices: Top-k expert IDs for full-width probabilities.
                May also supply cached IDs for a boolean routing mask.
            impl: Optional explicit implementation name.

        Returns:
            A tuple ``(dispatched_hidden, dispatched_probs, tokens_per_expert, handle)``.
        """
        return self._dispatch(
            "hybrid_ep_dispatch",
            hidden_states,
            routing_map,
            probs,
            ep_group,
            num_local_experts,
            router_topk,
            expert_indices=expert_indices,
            dtoh_stream=dtoh_stream,
            impl=impl,
        )

    def hybrid_ep_combine(
        self,
        hidden_states: torch.Tensor,
        handle: HybridEPHandle,
        *,
        impl: str | None = None,
    ) -> torch.Tensor:
        """Restore chunk order, exchange across EP, and unpermute to source rows.

        The native provider performs chunk sorting and merging directly in PyTorch.

        Args:
            hidden_states: Expert output features in local expert order.
            handle: Opaque state returned by ``hybrid_ep_dispatch``.
            impl: Optional explicit implementation name.

        Returns:
            Combined features with the source 2D token shape.
        """
        return self._dispatch(
            "hybrid_ep_combine",
            hidden_states,
            handle,
            impl=impl,
        )

    def virtual_expert_weight_exchange(
        self,
        fc1_bank: torch.Tensor,
        fc2_bank: torch.Tensor,
        context: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup | None = None,
        out: tuple[torch.Tensor, torch.Tensor],
        buffer_handle: object,
        dtype: torch.dtype,
        impl: str | None = None,
    ) -> None:
        """Push the FC1 and FC2 matrices selected by the copy plan into peer slots.

        Each FC supplies one contiguous weight bank in local expert order, with
        element dtype ``dtype`` and the per-expert shape of their corresponding
        slots in out. The caller keeps them alive on the push stream.
        buffer_handle maps the shared arena backing both FCs' slots.
        context has shape [ep_size, num_local_experts], with one row per destination.
        """
        self._dispatch(
            "virtual_expert_weight_exchange", fc1_bank, fc2_bank, context,
            ep_group=ep_group, out=out, buffer_handle=buffer_handle, dtype=dtype, impl=impl,
        )

    def virtual_expert_grad_reduce(
        self,
        grad_bank: torch.Tensor,
        replica_grad: torch.Tensor,
        context: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup | None = None,
        grad_buffer: torch.Tensor,
        arena_offset: int = 0,
        buffer_handle: object,
        dtype: torch.dtype,
        impl: str | None = None,
    ) -> None:
        """Add replica gradients to one FC's owner gradients in place.

        grad_bank is a contiguous owner gradient bank in local expert order,
        with element dtype ``dtype`` and replica_grad's per-expert shape. The
        caller keeps it alive on the reduction stream. replica_grad holds this
        rank's contributions in copy-plan order and may omit unused trailing
        slots. arena_offset locates the FC in grad_buffer, in elements.
        """
        self._dispatch(
            "virtual_expert_grad_reduce", grad_bank, replica_grad, context, ep_group=ep_group,
            grad_buffer=grad_buffer, arena_offset=arena_offset,
            buffer_handle=buffer_handle, dtype=dtype, impl=impl,
        )

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if not self.registry.list(spec_filter=lambda spec: spec.op_name == name):
            raise AttributeError(name)

        def facade(*args: Any, impl: str | None = None, **kwargs: Any):
            return self._dispatch(name, *args, impl=impl, **kwargs)

        return facade


__all__ = ["OpDispatcher"]
