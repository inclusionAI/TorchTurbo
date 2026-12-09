"""Derive a rank CPU set from the live NPU topology and current cpuset."""
from __future__ import annotations

import os
import re
import subprocess


def parse_cpus(value: str) -> set[int]:
    result = set()
    for part in value.split(","):
        bounds = part.split("-")
        lo = int(bounds[0])
        hi = int(bounds[-1])
        if lo < 0 or hi < lo or len(bounds) > 2:
            raise ValueError("Invalid CPU range")
        result.update(range(lo, hi + 1))
    return result


def parse_topology(text: str) -> dict[int, set[int]]:
    devices = {}
    for line in text.splitlines():
        match = re.match(r"^NPU(\d+)\s+", line.strip())
        if match and re.fullmatch(r"[0-9,-]+", line.split()[-1]):
            devices[int(match[1])] = parse_cpus(line.split()[-1])
    return devices


def select_cpus(topology: dict[int, set[int]], visible: list[int],
                local_rank: int, allowed: set[int]) -> set[int]:
    if len(set(visible)) != len(visible) or not 0 <= local_rank < len(visible):
        raise ValueError("Visible devices must be unique and contain this rank")
    device = visible[local_rank]
    candidates = topology[device] & allowed
    if not candidates:
        raise ValueError("No permitted CPU is local to this device")
    peers = [d for d in visible if topology[d] & allowed == candidates]
    position = peers.index(device)
    ordered = sorted(candidates)
    lo = len(ordered) * position // len(peers)
    hi = len(ordered) * (position + 1) // len(peers)
    if hi <= lo:
        raise ValueError("Not enough permitted CPUs for disjoint rank sets")
    return set(ordered[lo:hi])


def bind_local_rank():
    visible = [int(v) for v in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ",".join(str(i) for i in range(int(os.environ["LOCAL_WORLD_SIZE"])))).split(",")]
    local_rank = int(os.environ["LOCAL_RANK"])
    topology = parse_topology(subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True))
    allowed = set(os.sched_getaffinity(0))
    sets = [select_cpus(topology, visible, i, allowed) for i in range(len(visible))]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("Overlapping device CPU affinities require a different partition")
    selected = sets[local_rank]
    # Run before importing torch so subsequently created threads inherit the set.
    os.sched_setaffinity(0, selected)
    print("RANK_CPU_LOCALITY", local_rank, visible[local_rank], sorted(selected), flush=True)
    return selected
