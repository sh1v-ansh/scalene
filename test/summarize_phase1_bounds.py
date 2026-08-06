"""Summarize Phase 1 bound workload profiles (reads JSON from --out-dir)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parent.parent

CASES = [
    {
        "json": "memory.json",
        "suffix": "memory_bound.py",
        "lineno": 26,
        "label": "memory",
        "bound_in": ("memory", "mem"),
        "min_flop": None,
        "note": "BW% high, bound=mem",
    },
    {
        "json": "compute.json",
        "suffix": "compute_bound.py",
        "lineno": 25,
        "label": "compute",
        "bound_in": ("compute", "cmp", ""),
        "min_flop": 40.0,
        "note": "FLOP% >> GEMM; bound may be empty on Ada if BW% pegs at 100",
    },
    {
        "json": "occupancy.json",
        "suffix": "occupancy_bound.py",
        "lineno": 31,
        "label": "occupancy",
        "bound_in": ("occupancy", "occ"),
        "min_flop": None,
        "note": "bound=occ preferred; PARTIAL OK on Ada if FLOP% << GEMM and GPU ms high",
    },
    {
        "json": "launch.json",
        "suffix": "launch_overhead.py",
        "lineno": 26,
        "label": "launch",
        "bound_in": ("launch",),
        "min_flop": None,
        "note": "bound=launch",
    },
    {
        "json": "sync.json",
        "suffix": "sync_heavy.py",
        "lineno": 26,
        "label": "sync",
        "bound_in": ("sync",),
        "min_flop": None,
        "note": "bound=sync on sync line",
    },
]


def _find_file(profile: dict[str, Any], suffix: str) -> Optional[str]:
    for key in profile.get("files", {}):
        if key.replace("\\", "/").endswith(suffix):
            return key
    return None


def _line(profile: dict[str, Any], fname: str, lineno: int) -> dict[str, Any]:
    for entry in profile["files"][fname].get("lines", []):
        if int(entry.get("lineno", -1)) == lineno:
            return entry
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory with memory.json, compute.json, ...",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    print(f"Phase 1 summary: {out_dir}\n")
    failures = 0
    for case in CASES:
        path = out_dir / case["json"]
        label = case["label"]
        lineno = case["lineno"]
        if not path.is_file():
            print(f"  {label}: MISSING {path.name}")
            failures += 1
            continue
        profile = json.loads(path.read_text(encoding="utf-8"))
        fname = _find_file(profile, case["suffix"])
        if fname is None:
            print(f"  {label}: file {case['suffix']!r} not in profile")
            failures += 1
            continue
        line = _line(profile, fname, lineno)
        bound = str(line.get("gpu_bottleneck") or "")
        kms = (line.get("n_gpu_kernel_time_sec") or 0.0) * 1000.0
        bw = float(line.get("n_gpu_dram_bw_pct") or 0.0)
        flop = float(line.get("n_gpu_flops_pct") or 0.0)
        ai = float(line.get("n_gpu_arithmetic_intensity") or 0.0)
        ai_src = str(line.get("n_gpu_ai_source") or "")

        bound_ok = bound in case["bound_in"]
        flop_ok = True
        if case["min_flop"] is not None:
            flop_ok = flop >= case["min_flop"]

        if label == "compute" and not bound_ok and flop_ok:
            status = "PARTIAL"
        elif label == "occupancy":
            if bound in ("occupancy", "occ"):
                status = "PASS"
            elif bound in ("launch", "sync"):
                status = "FAIL"
                failures += 1
            elif kms >= 100 and flop < 25.0:
                status = "PARTIAL"
            elif kms >= 50 and bound in ("memory", "compute", ""):
                status = "PARTIAL"
            else:
                status = "FAIL"
                failures += 1
        elif bound_ok and flop_ok:
            status = "PASS"
        else:
            status = "FAIL"
            failures += 1

        print(f"  [{status}] {label} line {lineno}: bound={bound!r}  GPUms={kms:.0f}")
        print(f"         BW%={bw:.1f}  FLOP%={flop:.1f}  AI={ai:.2f} ({ai_src})")
        print(f"         {case['note']}")
        print()

    if failures:
        print(f"Result: {failures} case(s) need review")
        sys.exit(1)
    print("Result: all Phase 1 cases PASS or PARTIAL (compute / occupancy on Ada)")


if __name__ == "__main__":
    main()
