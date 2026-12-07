"""Heavier CUDA workload to exercise all CUPTI metrics (kernel ms, BW/F, AI, bound).

Quick start (Volta+ GPU, ``pip install -e .`` to pick up the CUPTI backend):

    scalene run --gpu -o cupti-bench.json test/cupti_bench.py
    scalene view cupti-bench.json

    scalene view --cli cupti-bench.json

Defaults target several seconds of GPU kernel time so PM Sampling counters are
more likely to populate. Edit ``SIZE`` / ``ITERS`` below to tune runtime.

Direct run (no profiler):

    python test/cupti_bench.py
"""

from __future__ import annotations

import os
import time

# --- tune these for longer runs / richer PM counters -------------------------
SIZE = int(os.environ.get("SCALENE_GPU_GEMM_SIZE", "4096"))
ITERS = int(os.environ.get("SCALENE_GPU_BENCH_ITERS", "200"))
WARMUP = int(os.environ.get("SCALENE_GPU_BENCH_WARMUP", "5"))


def run_matmul_loop(size: int, iters: int, device) -> float:
    import torch

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # CUPTI_BENCH_TARGET_LINE — most GPU kernel time should appear on the next line.
    for _ in range(iters):
        c = a @ b
        torch.cuda.synchronize()
    return float(c[0, 0].item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")

    device = torch.device("cuda")

    if WARMUP and not os.environ.get("SCALENE_CUPTI_SKIP_WARMUP"):
        run_matmul_loop(SIZE, WARMUP, device)

    t0 = time.perf_counter()
    result = run_matmul_loop(SIZE, ITERS, device)
    elapsed = time.perf_counter() - t0

    print(
        f"cupti_bench: size={SIZE} iters={ITERS} "
        f"wall={elapsed:.2f}s result={result:.4f}",
        flush=True,
    )
    wall_file = os.environ.get("CUPTI_BENCH_WALL_FILE")
    if wall_file:
        with open(wall_file, "w", encoding="utf-8") as f:
            f.write(f"{elapsed:.6f}\n")
            f.flush()
            os.fsync(f.fileno())


if __name__ == "__main__":
    main()
