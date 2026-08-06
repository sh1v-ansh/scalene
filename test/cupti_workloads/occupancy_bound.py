"""Phase 1 accuracy target: OCCUPANCY (under-filled SMs, low DRAM/compute utilization).

Profile (admin PowerShell, multipass required for occupancy counters):
    scalene run --gpu --gpu-pm-multipass -o OUT.json test/cupti_workloads/occupancy_bound.py

Ground truth:
    Hot line 31 (``c = torch.bmm(a, b)``): prefer gpu_bottleneck == occupancy (occ).

Uses batched small GEMMs (64 x 256^3) so each launch is long enough for PM multipass
(avoid launch classification) but does not saturate the GPU like square GEMM.

Ada note: if bound stays memory/empty but FLOP% is well below GEMM and GPU ms is
high, treat as PARTIAL — the occupancy classifier branch needs dram_bw and
compute_pct both below 30%%, which is rare on Ada when PM counters populate.
"""

from __future__ import annotations

BATCH = 64
M = 256
K = 256
N = 256
ITERS = 600
WARMUP = 10


def run_occupancy_loop(iters: int, device) -> float:
    import torch

    a = torch.randn(BATCH, M, K, device=device)
    b = torch.randn(BATCH, K, N, device=device)

    # CUPTI_HOT_LINE — batched small GEMMs (expect occ or low util vs square GEMM).
    for _ in range(iters):
        c = torch.bmm(a, b)
        torch.cuda.synchronize()
    return float(c.sum().item())


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    if WARMUP:
        run_occupancy_loop(WARMUP, device)
    result = run_occupancy_loop(ITERS, device)
    print(
        f"occupancy_bound: batch={BATCH} M={M} K={K} N={N} iters={ITERS} "
        f"result={result:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
