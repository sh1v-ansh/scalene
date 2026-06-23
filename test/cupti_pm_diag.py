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

    from scalene.scalene_cupti import ScaleneCUPTI

    cupti = ScaleneCUPTI()
    print("cupti available:", cupti.is_available())
    if not cupti.is_available():
        raise SystemExit(1)

    cupti.start()
    try:
        x = torch.randn(2048, 2048, device="cuda")
        for _ in range(20):
            y = x @ x.T
            torch.cuda.synchronize()

        cupti.flush()
        records = cupti.drain()
    finally:
        cupti.stop()

    total_ns = sum(r[3] for r in records)
    with_counters = [r for r in records if len(r) > 4 and r[4]]
    print(f"kernels drained: {len(records)}, total_ns={total_ns}")
    print(f"kernels with PM counters: {len(with_counters)}")
    if with_counters:
        sample = with_counters[0][4]
        print(f"sample counter keys ({len(sample)}):")
        for key in sorted(sample):
            print(f"  {key}: {sample[key]:.4g}")
    else:
        print("no PM counters attached (timestamp mismatch or PM inactive)")
        if records:
            print("first record:", records[0][:4])
    sys.exit(0 if with_counters else 2)


if __name__ == "__main__":
    main()
