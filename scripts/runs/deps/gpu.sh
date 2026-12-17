#!/bin/bash
set -e

if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    pip install torch==2.10.0
fi
