"""Build GitHub Actions matrices from execution plans."""

from __future__ import annotations

import json
from typing import Any

from ...contracts.planner_contract import ExecutionPlan


def matrix_outputs(plan: ExecutionPlan) -> dict[str, list[dict[str, Any]]]:
    """Build platform matrix entries without embedding full job payloads."""
    output = {"cpu_jobs": [], "container_jobs": []}
    for job in plan.jobs:
        item = {
            "job_id": job.id,
            "display_name": f"[{job.runtime.device.upper()}] {job.id}",
            "image_ref": job.runtime.image.ref,
            "device": job.runtime.device,
            "target": job.runtime.target,
            "runner": job.runtime.runner_label,
            "container_options": job.runtime.container_options,
            "timeout_minutes": job.timeout_minutes,
        }
        if job.runtime.device == "cpu":
            output["cpu_jobs"].append(item)
        if job.runtime.image.kind == "container":
            output["container_jobs"].append(item)
    return output


def github_outputs(plan: ExecutionPlan) -> dict[str, str]:
    """Return matrix values and counts ready for GITHUB_OUTPUT."""
    values: dict[str, str] = {}
    for key, items in matrix_outputs(plan).items():
        values[key] = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        values[f"{key[:-1]}_count"] = str(len(items))
    return values
