"""Phase 2 — ViT-B/16 inference (transformer attention + MLP blocks).

Profile:
    scalene run --gpu --gpu-pm-multipass --no-browser -o OUT.json test/cupti_torchbench/vit_infer.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda, run_timed_loop  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 16)
ITERS = env_int("CUPTI_TB_ITERS", 60)
WARMUP = env_int("CUPTI_TB_WARMUP", 3)


def main() -> None:
    import torch
    from torchvision.models import vit_b_16

    device = require_cuda()
    model = vit_b_16(weights=None).to(device).eval()
    x = torch.randn(BATCH, 3, 224, 224, device=device)

    def step() -> None:
        # CUPTI_HOT_LINE — ViT forward.
        with torch.no_grad():
            y = model(x)
        torch.cuda.synchronize(device)
        _ = float(y.sum())

    run_timed_loop(step, iters=ITERS, warmup=WARMUP, label=f"vit_infer batch={BATCH}")


if __name__ == "__main__":
    main()
