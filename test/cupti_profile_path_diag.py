"""Simulate Scalene's CUPTI finalize path (run: python test/cupti_profile_path_diag.py).

Unlike test/cupti_pm_diag.py (single drain before stop), this mimics the
profiler: flush/sync during the loop, then drain before stop, stop, force drain.
"""

from __future__ import annotations

import sys


def main() -> None:
    try:
        import torch
    except ImportError:
        raise SystemExit("torch required") from None
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    from scalene.scalene_cupti import ScaleneCUPTI
    from scalene.scalene_statistics import (
        Filename,
        GPUStatistics,
        LineNumber,
    )
    from scalene.scalene_torch import set_cupti_gpu_profiling_active

    set_cupti_gpu_profiling_active(True)
    cupti = ScaleneCUPTI()
    gpu = GPUStatistics()
    print("cupti available:", cupti.is_available())
    if not cupti.is_available():
        raise SystemExit(1)

    this_file = __file__

    cupti.start()
    try:
        for _ in range(20):
            a = torch.randn(2048, 2048, device="cuda")
            b = torch.randn(2048, 2048, device="cuda")
            y = a @ b
            torch.cuda.synchronize()
            # During profiling: flush + sync events only (no kernel drain).
            cupti.flush()
            cupti.drain_sync_events()

        # Finalize like scalene_profiler._finalize_gpu_cupti_stats().
        cupti.flush()
        records = cupti.drain()
        cupti.stop()
        records += cupti.drain(force=True)
        cupti.drain_sync_events()
    finally:
        pass

    for record in records:
        filename, lineno, _device, duration_ns = record[:4]
        counters = record[4] if len(record) > 4 else {}
        gpu.record_kernel(Filename(filename), LineNumber(lineno), duration_ns, counters)

    with_counters = [r for r in records if len(r) > 4 and r[4]]
    print(f"kernels drained: {len(records)}, with PM counters: {len(with_counters)}")
    if with_counters:
        sample = with_counters[0][4]
        print("sample counter keys:", sorted(sample.keys()))
        for key in sorted(sample):
            print(f"  {key}: {sample[key]:.4g}")

    peak = 0.0
    for fname in gpu.gpu_kernel_time:
        for lineno in gpu.gpu_kernel_time[fname]:
            pct = gpu.effective_dram_bw_pct(fname, lineno, peak)
            if pct > peak:
                peak = pct
                best = (str(fname), int(lineno), pct)
    if peak >= 1.0:
        print(f"best effective_dram_bw_pct: {best[2]:.1f} on {best[0]}:{best[1]}")
        sys.exit(0)
    print("effective_dram_bw_pct stayed 0 (PM unavailable or attach failed)")
    sys.exit(2)


if __name__ == "__main__":
    from scalene.scalene_torch import set_cupti_gpu_profiling_active

    try:
        main()
    finally:
        set_cupti_gpu_profiling_active(False)
