"""Build device availability checks for the job interpreter."""

from __future__ import annotations

import sys

_PROBE_CODE = {
    "cpu": "import torch",
    "npu": (
        "import torch, torch_npu; "
        "assert torch.npu.is_available() and torch.npu.device_count() > 0"
    ),
    "gpu": (
        "import torch; "
        "assert torch.cuda.is_available() and torch.cuda.device_count() > 0"
    ),
}


def probe_command(device: str) -> list[str]:
    return [sys.executable, "-c", _PROBE_CODE[device]]
