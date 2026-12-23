"""Runtime NUMA CPU affinity binding."""

from __future__ import annotations

import errno
import os
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..logging import get_logger

logger = get_logger(__name__)
_SYSFS_ROOT = Path("/sys/devices/system/node")


class NumaBindingMode(StrEnum):
    """CPU allocation modes for local ranks sharing NUMA topology."""

    DEFAULT = "default"
    SHARED = "shared"
    SPLIT = "split"


@dataclass
class NumaBindingConfig:
    """Independent runtime NUMA policy.

    ``default`` leaves CPU affinity unchanged. ``shared`` binds all local
    ranks on a NUMA node to that node's CPUs, and ``split`` partitions each
    node's CPUs exclusively across its local ranks.
    """

    mode: NumaBindingMode = NumaBindingMode.DEFAULT

    def __post_init__(self) -> None:
        self.mode = NumaBindingMode(self.mode)


class NumaAffinityBinder:
    """Plan and apply CPU affinity for the current local rank.

    Affinity is intentionally persistent: all existing threads are moved to
    the selected CPU set and remain there for the process lifetime.
    """

    def __init__(self, mode: NumaBindingMode) -> None:
        self.mode = mode

    def bind(
        self,
        local_rank: int | None = None,
        local_world_size: int | None = None,
    ) -> None:
        if self.mode is NumaBindingMode.DEFAULT:
            return
        if local_rank is None or local_world_size is None:
            try:
                if local_rank is None:
                    local_rank = int(os.environ["LOCAL_RANK"])
                if local_world_size is None:
                    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
            except KeyError as exc:
                raise ValueError(
                    "NUMA binding requires LOCAL_RANK and LOCAL_WORLD_SIZE"
                ) from exc
        node_id, cpus = self._plan(local_rank, local_world_size)
        self._bind_existing_threads(cpus)
        logger.info(
            "[runtime] NUMA binding local_rank=%d node=%d cpus=%s",
            local_rank,
            node_id,
            ",".join(map(str, cpus)),
        )

    def _plan(
        self,
        local_rank: int,
        local_world_size: int,
    ) -> tuple[int, tuple[int, ...]]:
        if local_world_size <= 0 or not 0 <= local_rank < local_world_size:
            raise ValueError(
                f"Invalid local rank {local_rank} for local world size "
                f"{local_world_size}"
            )

        allowed = set(os.sched_getaffinity(0))
        available_nodes = self._available_nodes(allowed)
        if not available_nodes:
            raise ValueError("No NUMA node intersects the process CPU affinity")

        rank_counts = self._allocate_local_ranks(
            local_world_size,
            available_nodes,
        )
        rank_start = 0
        for node_ordinal, (node_id, node_cpus) in enumerate(available_nodes):
            num_ranks = rank_counts[node_ordinal]
            if local_rank < rank_start + num_ranks:
                rank_index = local_rank - rank_start
                cpus = self._cpus_for_local_rank(
                    node_cpus,
                    rank_index,
                    num_ranks,
                )
                return node_id, cpus
            rank_start += num_ranks

        raise RuntimeError("NUMA rank allocation is inconsistent")

    def _available_nodes(
        self,
        allowed_cpus: set[int],
    ) -> list[tuple[int, tuple[int, ...]]]:
        nodes: list[tuple[int, tuple[int, ...]]] = []
        for path in sorted(_SYSFS_ROOT.iterdir()):
            if not path.name.startswith("node") or not path.name[4:].isdigit():
                continue
            cpulist = path / "cpulist"
            node_cpus = tuple(
                sorted(
                    set(self._expand_cpu_list(cpulist.read_text().strip()))
                    & allowed_cpus,
                )
            )
            if node_cpus:
                nodes.append((int(path.name.removeprefix("node")), node_cpus))
        return nodes

    def _allocate_local_ranks(
        self,
        local_world_size: int,
        available_nodes: list[tuple[int, tuple[int, ...]]],
    ) -> list[int]:
        capacities = [len(cpus) for _, cpus in available_nodes]
        if (
            self.mode is NumaBindingMode.SPLIT
            and local_world_size > sum(capacities)
        ):
            raise ValueError(
                f"{local_world_size} local ranks cannot share "
                f"{sum(capacities)} CPUs in split mode"
            )

        rank_counts = [0] * len(available_nodes)
        for node in range(min(local_world_size, len(available_nodes))):
            rank_counts[node] = 1
        for _ in range(local_world_size - sum(rank_counts)):
            candidates = [
                node
                for node, _capacity in enumerate(capacities)
                if (
                    self.mode is NumaBindingMode.SHARED
                    or rank_counts[node] < capacities[node]
                )
            ]
            selected = max(
                candidates,
                key=lambda node: capacities[node] / (rank_counts[node] + 1),
            )
            rank_counts[selected] += 1
        return rank_counts

    def _cpus_for_local_rank(
        self,
        node_cpus: tuple[int, ...],
        rank_index: int,
        num_ranks: int,
    ) -> tuple[int, ...]:
        if self.mode is NumaBindingMode.SHARED:
            return node_cpus
        base, remainder = divmod(len(node_cpus), num_ranks)
        count = base + (rank_index < remainder)
        start = rank_index * base + min(rank_index, remainder)
        return node_cpus[start : start + count]

    @staticmethod
    def _bind_existing_threads(cpus: Collection[int]) -> None:
        target = set(cpus)
        for path in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(path.name), target)
            except OSError as exc:
                if exc.errno != errno.ESRCH:
                    raise

    @staticmethod
    def _expand_cpu_list(spec: str) -> list[int]:
        cpus: list[int] = []
        for part in spec.split(","):
            if "-" in part:
                start, end = part.split("-", 1)
                end_cpu = int(end) + 1
                cpus.extend(range(int(start), end_cpu))
            else:
                cpus.append(int(part))
        return cpus
