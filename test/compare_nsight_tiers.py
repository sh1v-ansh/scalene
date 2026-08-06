"""Compare PM sampling (multipass) and range tiers against Nsight on cupti_bench GEMM.

The paired script runs both tiers; this tool prints side-by-side expectations:

  * **PM multipass** (~15-25% overhead): directional BW/F, hybrid AI when bytes exist,
    bounds often blank on Ada until stall pass (P2).
  * **Range** (expert, kernel replay): exact bytes, sass_static AI with GEMM_SIZE,
    SM/TC from PM when schedulable else gemm_static estimates on Ada WDDM.

Usage::

    python test/compare_nsight_tiers.py \\
        --multipass-json OUT/multipass.json \\
        --range-json OUT/range-gemm.json \\
        --ncu-rep OUT/gemm.ncu-rep \\
        --hot-line 37 --iters 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Reuse Nsight helpers from range compare.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_nsight_range import (  # noqa: E402
    GEMM_SIZE,
    _estimate_range_replay_count,
    _line_by_lineno,
    _parse_ncu_details_table,
    _pct_agreement,
    _run_ncu_csv,
    _run_ncu_import,
)


def _tier_row(profile: dict, hot_line: int, label: str, iters: int) -> dict[str, object]:
    hot = _line_by_lineno(profile, hot_line)
    mode = profile.get("gpu_pm_mode", "?")
    kernel_sec = float(hot.get("n_gpu_kernel_time_sec", 0) or 0)
    per_ms = (kernel_sec / iters * 1000.0) if iters > 0 else 0.0
    return {
        "tier": label,
        "mode": mode,
        "precision": hot.get("gpu_counter_precision", ""),
        "kernel_ms": per_ms,
        "dram_bw_pct": float(hot.get("n_gpu_dram_bw_pct", 0) or 0),
        "sm_pct": float(hot.get("n_gpu_flops_pct", 0) or 0),
        "tc_pct": float(hot.get("n_gpu_tensor_core_pct", 0) or 0),
        "ai": float(hot.get("n_gpu_arithmetic_intensity", 0) or 0),
        "ai_src": str(hot.get("n_gpu_ai_source", "") or ""),
        "bound": str(hot.get("gpu_bottleneck", "") or ""),
        "dram_bytes": float(hot.get("n_gpu_dram_bytes", 0) or 0),
        "replays": int(hot.get("n_gpu_range_replay_count", 0) or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PM vs range vs Nsight")
    parser.add_argument("--multipass-json", type=Path, required=True)
    parser.add_argument("--range-json", type=Path, required=True)
    parser.add_argument("--ncu-rep", type=Path, required=True)
    parser.add_argument("--hot-line", type=int, default=37)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    mp = json.loads(args.multipass_json.read_text(encoding="utf-8"))
    rg = json.loads(args.range_json.read_text(encoding="utf-8"))
    ncu_text = _run_ncu_import(args.ncu_rep)
    ncu = _parse_ncu_details_table(ncu_text)
    ncu_csv = _run_ncu_csv(args.ncu_rep)

    ncu_dram = (
        ncu_csv.get("dram__bytes_read.sum", 0.0) + ncu_csv.get("dram__bytes_write.sum", 0.0)
    )
    ncu_sm = ncu.get("Compute (SM) Throughput", (0.0, "%"))[0] or ncu_csv.get(
        "sm__throughput.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    ncu_bw = ncu.get("DRAM Throughput", (0.0, "%"))[0] or ncu_csv.get(
        "dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    naive_ai = (2.0 * GEMM_SIZE**3 / ncu_dram) if ncu_dram > 0 else 0.0

    mp_row = _tier_row(mp, args.hot_line, "PM multipass (sampling)", args.iters)
    rg_row = _tier_row(rg, args.hot_line, "Range (expert replay)", args.iters)

    print("=== Scalene tiers vs Nsight (cupti_bench GEMM) ===")
    print(f"Nsight: DRAM {ncu_bw:.1f}% elapsed, SM {ncu_sm:.1f}%, AI~{naive_ai:.0f}, bytes {ncu_dram/1e6:.0f} MB/launch")
    print()
    print(f"{'Tier':<28} {'mode':<10} {'AI':<8} {'ai_src':<20} {'BW%':<8} {'SM%':<8} {'bound'}")
    print("-" * 95)
    for row in (mp_row, rg_row):
        print(
            f"{row['tier']:<28} {row['mode']:<10} "
            f"{row['ai']:<8.1f} {row['ai_src']:<20} "
            f"{row['dram_bw_pct']:<8.1f} {row['sm_pct']:<8.1f} {row['bound'] or '(blank)'}"
        )
    print()
    print("What each tier is for:")
    print("  PM multipass  — default profiling (~15-25% overhead). Directional roofline,")
    print("                  hybrid sass_static AI when dram bytes + GEMM_SIZE are available.")
    print("                  Bound often blank on Ada until stall-counter pass (P2).")
    print("                  BW%: PM active-only often reads ~100% (not Nsight SOL elapsed);")
    print("                  blank when saturated — compare AI/bound, not raw BW% on multipass.")
    print("  Range         — optional --gpu-pm-precise=hot. Kernel replay for exact bytes;")
    print("                  sass_static AI; BW% from per-replay bytes / per-launch time (~Nsight);")
    print("                  SM/TC from PM when Ada schedules them, else gemm_static estimate.")
    print()
    cum = float(rg_row["dram_bytes"])
    replays = int(rg_row["replays"]) or _estimate_range_replay_count(cum, ncu_dram)
    if cum > 0 and ncu_dram > 0:
        per = cum / max(replays, 1)
        print(
            f"Range bytes/replay: {per/1e6:.1f} MB vs Nsight {ncu_dram/1e6:.1f} MB — "
            f"{_pct_agreement(per, ncu_dram, 25.0)}"
        )
    if rg_row["ai_src"] == "sass_static":
        print(
            f"Range sass_static AI {rg_row['ai']:.0f} vs Nsight naive {naive_ai:.0f} — "
            f"{_pct_agreement(float(rg_row['ai']), naive_ai, 15.0)}"
        )
    if mp_row["ai_src"] == "estimated_roofline":
        print(
            "PM tier AI is estimated_roofline (~5-10 on Ada conv/GEMM multipass) — "
            "not comparable to Nsight FLOP/byte. Needs measured bytes for sass_static."
        )


if __name__ == "__main__":
    main()
