"""Run the optional Qwen3.5-35B full-training schedules with ms-swift SFT."""
from pathlib import Path
import os
import runpy


def main() -> None:
    from low_precision_training.numa_locality import bind_local_rank

    bind_local_rank()
    os.environ.setdefault("TORCHAO_ASCEND_AUTO_ACTIVATE", "0")
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    from low_precision_training.backend_compat import activate
    activate()
    from low_precision_training.runtime import install
    install()
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "run_swift.py"), run_name="__main__")


if __name__ == "__main__":
    main()
