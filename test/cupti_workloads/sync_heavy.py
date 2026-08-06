"""Phase 1 accuracy target: SYNC (explicit cudaDeviceSynchronize on hot path).

Profile (admin PowerShell, default --gpu):
    scalene run --gpu -o OUT.json test/cupti_workloads/sync_heavy.py

Ground truth:
    Hot line 24 (``c = a @ b``): kernel ms present.
    Line 26 (``torch.cuda.synchronize()``): gpu_bottleneck == sync.
"""

from __future__ import annotations

SIZE = 2048
ITERS = 40


def run_sync_heavy(size: int, iters: int, device) -> float:
    import torch

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    for _ in range(iters):
        c = a @ b
        # CUPTI_SYNC_LINE — expect bound=sync on the next line.
        torch.cuda.synchronize()
        torch.cuda.synchronize()
    return float(c[0, 0].item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    run_sync_heavy(SIZE, 3, device)
    result = run_sync_heavy(SIZE, ITERS, device)
    print(f"sync_heavy: size={SIZE} iters={ITERS} result={result:.4f}", flush=True)


if __name__ == "__main__":
    main()
