"""Phase 2 — ResNet-50 training step (forward + backward + optimizer).

Profile:
    scalene run --gpu --gpu-pm-multipass --no-browser -o OUT.json test/cupti_torchbench/resnet50_train.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 32)
ITERS = env_int("CUPTI_TB_ITERS", 50)
WARMUP = env_int("CUPTI_TB_WARMUP", 3)


def main() -> None:
    import torch
    from torchvision.models import resnet50

    device = require_cuda()
    model = resnet50(weights=None).to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(BATCH, 3, 224, 224, device=device)
    target = torch.randint(0, 1000, (BATCH,), device=device)

    if WARMUP:
        opt.zero_grad(set_to_none=True)
        loss = model(x).sum()
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)

    for _ in range(ITERS):
        opt.zero_grad(set_to_none=True)
        # CUPTI_HOT_LINE — forward (backward also gets GPU ms on adjacent lines).
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)

    print(f"resnet50_train: batch={BATCH} iters={ITERS} loss={float(loss):.4f}", flush=True)


if __name__ == "__main__":
    main()
