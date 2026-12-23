"""Runtime input restoration and FSDP hooks for activation recomputation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple
from weakref import ReferenceType, ref

import torch
from torch import nn
from torch.autograd.graph import saved_tensors_hooks
from torch.utils._pytree import tree_leaves

from torchturbo.utils.torch_utils import torch_version

if TYPE_CHECKING:
    from torchturbo.models.modules.moe.moe_layer import BaseMoELayer, MoERuntimeInputs

if torch_version() >= (2, 6, 0):
    from torch.distributed.fsdp._fully_shard import FSDPModule
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
else:  # pragma: no cover - torch<2.6 compatibility
    from torch.distributed._composable.fsdp._fsdp_common import TrainingState
    from torch.distributed._composable.fsdp.fully_shard import FSDPModule


class _SavedCheckpointInput(NamedTuple):
    value: torch.Tensor
    version: int
    device: torch.device
    source: ReferenceType[torch.Tensor] | None


@contextmanager
def offload_checkpoint_input(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Iterator[None]:
    """Store the first positional input of a non-reentrant checkpoint on CPU."""
    first = args[0] if args else None
    if (
        type(first) is not torch.Tensor
        or first.layout != torch.strided
        or first.device.type in {"cpu", "meta"}
        or not torch.is_grad_enabled()
        # Copying a non-dense slice can change its strides during recomputation.
        or first.storage_offset() != 0
        or not torch.ops.aten.is_non_overlapping_and_dense.default(first)
        or any(
            isinstance(value, torch.Tensor) and torch._C._is_alias_of(first, value)
            for value in tree_leaves((args[1:], kwargs))
        )
    ):
        yield
        return

    # Checkpoint saves positional inputs before installing its own hooks.
    # Avoid retaining the device activation for the lifetime of the saved hook.
    input_id = id(first)

    def pack(tensor: torch.Tensor) -> _SavedCheckpointInput:
        if id(tensor) == input_id:
            host = tensor.detach().to(device="cpu")
            source = tensor if tensor._base is None else tensor._base
            return _SavedCheckpointInput(host, tensor._version, tensor.device, ref(source))
        return _SavedCheckpointInput(tensor.detach(), tensor._version, tensor.device, None)

    def unpack(saved: _SavedCheckpointInput) -> torch.Tensor:
        # Custom hooks bypass autograd's version check. A live source
        # retains its version counter. Otherwise the host copy is a snapshot.
        original = saved.value if saved.source is None else saved.source()
        if original is not None and original._version != saved.version:
            raise RuntimeError("A checkpoint input was modified in place after forward.")
        return saved.value if saved.source is None else saved.value.to(saved.device)

    with saved_tensors_hooks(pack, unpack):
        yield


@contextmanager
def restore_moe_runtime_inputs(
    snapshot: tuple[tuple[BaseMoELayer, MoERuntimeInputs], ...],
) -> Iterator[None]:
    """Use each graph's captured inputs and restore the caller's inputs on exit."""
    with ExitStack() as stack:
        for moe, inputs in snapshot:
            if moe.config.moe_virtual_expert_load_balance:
                stack.enter_context(moe.token_dispatcher._comm_manager.recompute_context())
            stack.callback(moe.set_runtime_inputs, moe._runtime_inputs)
            moe.set_runtime_inputs(inputs)
        yield


def _unshard_before_forward(submodule: FSDPModule, _args: tuple[Any, ...]) -> None:
    # FSDP before 2.11 skips unsharding units still marked PRE_BACKWARD,
    # even if an earlier graph already resharded their parameters.
    submodule.unshard()


def _restart_reentrant_forward(submodule: FSDPModule, _args: tuple[Any, ...]) -> None:
    # Reentrant recomputation builds a new autograd graph. FSDP must run
    # its forward hooks again to attach gradient reduction hooks, even
    # if another graph already used this unit in the same backward.
    # Reset only the module hook state; FSDP owns the parameter state.
    submodule._get_fsdp_state()._training_state = TrainingState.IDLE


@contextmanager
def fsdp_recompute_context(module: nn.Module, use_reentrant: bool) -> Iterator[None]:
    """Prepare descendant FSDP units only while recomputation is active.

    Non-reentrant early-stop can skip FSDP's post-forward cleanup, so it must
    unshard without restarting the forward lifecycle. Reentrant recomputation
    needs that lifecycle to attach gradient reduction hooks to its new graph.
    """
    if not use_reentrant and torch_version() >= (2, 11, 0):
        yield
        return
    hook = _restart_reentrant_forward if use_reentrant else _unshard_before_forward
    with ExitStack() as stack:
        # Prepare each nested unit when it runs, keeping normal backward
        # resharding and limiting live full parameters.
        for child in module.modules():
            if child is not module and isinstance(child, FSDPModule):
                handle = child.register_forward_pre_hook(hook, prepend=use_reentrant)
                stack.callback(handle.remove)
        yield
