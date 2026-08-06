"""Phase 2 — ResNet-50 inference (conv + GEMM mix, TorchBench-style).

Profile (admin PowerShell, multipass for BW%/FLOP%):
    scalene run --gpu --gpu-pm-multipass --no-browser -o OUT.json test/cupti_torchbench/resnet50_infer.py

Pass criteria (Phase 2): GPU ms on forward line inside this file; PM columns on hot line.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda, run_timed_loop  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 32)
ITERS = env_int("CUPTI_TB_ITERS", 80)
WARMUP = env_int("CUPTI_TB_WARMUP", 5)


def main() -> None:
    import torch
    from torchvision.models import resnet50

    device = require_cuda()
    model = resnet50(weights=None).to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)

    def step() -> None:
        # CUPTI_HOT_LINE — ResNet forward (expect highest GPU ms here).
        with torch.no_grad():
            y = model(x)
        torch.cuda.synchronize(device)
        _ = float(y.sum())

    run_timed_loop(step, iters=ITERS, warmup=WARMUP, label=f"resnet50_infer batch={BATCH}")


if __name__ == "__main__":
    main()
