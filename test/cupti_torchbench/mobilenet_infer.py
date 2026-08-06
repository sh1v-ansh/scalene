"""Phase 2 — MobileNetV3 inference (depthwise + pointwise convs).

Profile:
    scalene run --gpu --gpu-pm-multipass --no-browser -o OUT.json test/cupti_torchbench/mobilenet_infer.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda, run_timed_loop  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 64)
ITERS = env_int("CUPTI_TB_ITERS", 100)
WARMUP = env_int("CUPTI_TB_WARMUP", 5)


def main() -> None:
    import torch
    from torchvision.models import mobilenet_v3_small

    device = require_cuda()
    model = mobilenet_v3_small(weights=None).to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)

    def step() -> None:
        # CUPTI_HOT_LINE — MobileNet forward.
        with torch.no_grad():
            y = model(x)
        torch.cuda.synchronize(device)
        _ = float(y.sum())

    run_timed_loop(step, iters=ITERS, warmup=WARMUP, label=f"mobilenet_infer batch={BATCH}")


if __name__ == "__main__":
    main()
