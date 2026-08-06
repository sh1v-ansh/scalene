"""Phase 2 — AlexNet inference (small/fast model, launch-overhead sensitivity).

Profile:
    scalene run --gpu --no-browser -o OUT.json test/cupti_torchbench/alexnet_infer.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda, run_timed_loop  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 128)
ITERS = env_int("CUPTI_TB_ITERS", 200)
WARMUP = env_int("CUPTI_TB_WARMUP", 10)


def main() -> None:
    import torch
    from torchvision.models import alexnet

    device = require_cuda()
    model = alexnet(weights=None).to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)

    def step() -> None:
        # CUPTI_HOT_LINE — AlexNet forward.
        with torch.no_grad():
            y = model(x)
        torch.cuda.synchronize(device)
        _ = float(y.sum())

    run_timed_loop(step, iters=ITERS, warmup=WARMUP, label=f"alexnet_infer batch={BATCH}")


if __name__ == "__main__":
    main()
