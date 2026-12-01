# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Input normalization for activation checkpointing.

Adapted from FSDPTurbo's ``_flatten_call`` in memory/recompute/recompute.py,
revision 41db9e49b40b052944f8f301ba02edf254124407. Adds a typed helper for the
TorchTurbo FSDP2 backend's reentrant and non-reentrant checkpoint paths.
"""

from collections.abc import Callable
from typing import Any

from torch.utils._pytree import tree_flatten, tree_unflatten


def flatten_checkpoint_inputs(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any],
) -> tuple[Callable[..., Any], list[Any]]:
    """Expose all input leaves as checkpoint arguments, preserving aliases.

    Args:
        function: Forward callable to invoke with the reconstructed input tree.
        args: Positional inputs, including PyTorch pytree containers.
        kwargs: Keyword inputs, including PyTorch pytree containers.

    Returns:
        A callable accepting unique positional leaves and those leaves. The
        callable retains the tree structure and slot indices, not input tensors.
    """
    leaves, tree_spec = tree_flatten((args, kwargs))
    unique_leaves, leaf_indices, slots = [], {}, []
    for leaf in leaves:
        identity = id(leaf)
        if identity not in leaf_indices:
            leaf_indices[identity] = len(unique_leaves)
            unique_leaves.append(leaf)
        slots.append(leaf_indices[identity])

    def flattened_forward(*values):
        call_args, call_kwargs = tree_unflatten(
            [values[slot] for slot in slots], tree_spec,
        )
        return function(*call_args, **call_kwargs)

    return flattened_forward, unique_leaves
