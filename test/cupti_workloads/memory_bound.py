"""Phase 1 accuracy target: MEMORY (DRAM-bound GEMM).

Profile (admin PowerShell, multipass recommended for BW%/AI):
    scalene run --gpu --gpu-pm-multipass -o OUT.json test/cupti_workloads/memory_bound.py

Ground truth:
    Hot line 26 (``c = a @ b``): gpu_bottleneck == memory, BW% high, FLOP% lower than compute-bound.
    Line 27 (``torch.cuda.synchronize()``): may show sync.
"""

from __future__ import annotations

SIZE = 4096
ITERS = 150
WARMUP = 3


def run_memory_loop(size: int, iters: int, device) -> float:
    import torch

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # CUPTI_HOT_LINE — memory-bound GEMM (expect bound=memory).
    for _ in range(iters):
        c = a @ b
        torch.cuda.synchronize()
    return float(c[0, 0].item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    if WARMUP:
        run_memory_loop(SIZE, WARMUP, device)
    result = run_memory_loop(SIZE, ITERS, device)
    print(
        f"memory_bound: size={SIZE} iters={ITERS} result={result:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
