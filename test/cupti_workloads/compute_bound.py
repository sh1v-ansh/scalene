"""Phase 1 accuracy target: COMPUTE (elementwise-heavy, high FLOP% vs GEMM).

Profile (admin PowerShell, multipass):
    scalene run --gpu --gpu-pm-multipass -o OUT.json test/cupti_workloads/compute_bound.py

Ground truth:
    Hot line 25 (``x = a * b + c``): FLOP% >> mem-bound GEMM; bound compute or cmp.
"""

from __future__ import annotations

SIZE = 8192
ITERS = 120


def run_compute_loop(size: int, iters: int, device) -> float:
    import torch

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    c = torch.randn(size, size, device=device)

    # CUPTI_HOT_LINE — compute-heavy elementwise chain (expect bound=compute/cmp).
    for _ in range(iters):
        x = a * b + c
        x = torch.sin(x) + torch.cos(x)
        x = torch.tanh(x * 0.5) + x
        torch.cuda.synchronize()
    return float(x[0, 0].item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    run_compute_loop(SIZE, 5, device)
    result = run_compute_loop(SIZE, ITERS, device)
    print(f"compute_bound: size={SIZE} iters={ITERS} result={result:.4f}", flush=True)


if __name__ == "__main__":
    main()
