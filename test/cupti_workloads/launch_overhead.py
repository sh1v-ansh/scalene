"""Phase 1 accuracy target: LAUNCH (many tiny kernels, short GPU duration).

Profile (admin PowerShell, default --gpu is enough):
    scalene run --gpu -o OUT.json test/cupti_workloads/launch_overhead.py

Ground truth:
    Hot line 26 (tiny add): gpu_bottleneck == launch.
    PM columns may be empty; GPU ms attribution is the primary check.
"""

from __future__ import annotations

CHUNK = 64
# Default kept modest: each iter syncs under Scalene, so 3000+ iters can run 30+ min.
ITERS = int(__import__("os").environ.get("CUPTI_LAUNCH_ITERS", "400"))


def run_tiny_kernels(iters: int, device) -> float:
    import torch

    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)

    # CUPTI_HOT_LINE — tiny kernels (expect bound=launch).
    for _ in range(iters):
        _ = a[:CHUNK, :CHUNK] + b[:CHUNK, :CHUNK]
        torch.cuda.synchronize()
    return float(a[0, 0].item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    result = run_tiny_kernels(ITERS, device)
    print(f"launch_overhead: chunk={CHUNK} iters={ITERS} result={result:.4f}", flush=True)


if __name__ == "__main__":
    main()
