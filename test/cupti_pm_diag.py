"""Quick PM Sampling diagnostic (run: python test/cupti_pm_diag.py)."""

from __future__ import annotations

import sys


def main() -> None:
    try:
        import torch
    except ImportError:
        raise SystemExit("torch required") from None
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    from scalene.scalene_cupti import ScaleneCUPTI, parse_kernel_record

    cupti = ScaleneCUPTI()
    print("cupti available:", cupti.is_available())
    if not cupti.is_available():
        raise SystemExit(1)

    cupti.start()
    try:
        for _ in range(20):
            # Fresh allocations each iter so DRAM bytes are not always zero (L2 hot).
            a = torch.randn(2048, 2048, device="cuda")
            b = torch.randn(2048, 2048, device="cuda")
            y = a @ b
            torch.cuda.synchronize()

        cupti.flush()
        records = cupti.drain()
    finally:
        cupti.stop()

    parsed_records = [parse_kernel_record(record) for record in records]
    total_ns = sum(r[3] for r in parsed_records)
    with_counters = [r for r in parsed_records if r[6]]
    print(f"kernels drained: {len(records)}, total_ns={total_ns}")
    print(f"kernels with nonempty counters: {len(with_counters)}")
    if with_counters:
        sample = with_counters[0][6]
        print(f"sample counter keys ({len(sample)}):")
        for key in sorted(sample):
            print(f"  {key}: {sample[key]:.4g}")
    else:
        print("no PM counters attached")
        print(
            "Check PM support and GPU counter permissions (run PowerShell as "
            "Administrator, or enable GPU performance counters in NVIDIA Control Panel)."
        )
        if records:
            print("first record:", records[0][:4])
            print("counter dict on first kernel:", parsed_records[0][6])
    sys.exit(0 if with_counters else 2)


if __name__ == "__main__":
    main()
