"""Phase 2 — Transformer encoder stack (attention + GEMM, no HuggingFace dep).

Profile:
    scalene run --gpu --gpu-pm-multipass --no-browser -o OUT.json test/cupti_torchbench/transformer_infer.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import env_int, require_cuda, run_timed_loop  # noqa: E402

BATCH = env_int("CUPTI_TB_BATCH", 32)
SEQ = env_int("CUPTI_TB_SEQ", 128)
DIM = env_int("CUPTI_TB_DIM", 512)
LAYERS = env_int("CUPTI_TB_LAYERS", 4)
ITERS = env_int("CUPTI_TB_ITERS", 80)
WARMUP = env_int("CUPTI_TB_WARMUP", 5)


def main() -> None:
    import torch

    device = require_cuda()
    layer = torch.nn.TransformerEncoderLayer(
        d_model=DIM,
        nhead=8,
        dim_feedforward=DIM * 4,
        batch_first=True,
        device=device,
    )
    encoder = torch.nn.TransformerEncoder(layer, num_layers=LAYERS).eval()
    x = torch.randn(BATCH, SEQ, DIM, device=device)

    def step() -> None:
        # CUPTI_HOT_LINE — transformer forward.
        with torch.no_grad():
            y = encoder(x)
        torch.cuda.synchronize(device)
        _ = float(y.sum())

    run_timed_loop(
        step,
        iters=ITERS,
        warmup=WARMUP,
        label=f"transformer_infer batch={BATCH} seq={SEQ} dim={DIM}",
    )


if __name__ == "__main__":
    main()
