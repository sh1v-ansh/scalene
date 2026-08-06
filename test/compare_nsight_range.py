"""Compare Scalene range profiling (exact PM) with Nsight Compute.

Focus: measured DRAM bytes, AI source, tensor-core throughput, and whether
range ``gpu_counter_precision=exact`` agrees with Nsight SOL on GEMM.

Important: ``n_gpu_dram_bytes`` in range mode is the **cumulative sum across
range kernel replays** (early-complete after ~4 paired samples), **not**
total bytes across all profile loop iterations. Do **not** divide by ``--iters``.

Usage::

    python test/compare_nsight_range.py \\
        --scalene-json OUT/range-gemm.json \\
        --ncu-rep OUT/gemm.ncu-rep \\
        --hot-line 37 --iters 200
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

GEMM_SIZE = 4096


def _line_by_lineno(profile: dict[str, Any], lineno: int) -> dict[str, Any]:
    for _fname, fdata in profile.get("files", {}).items():
        for line in fdata.get("lines", []):
            if int(line.get("lineno", -1)) == lineno:
                return line
    return {}


def _pct_agreement(a: float, b: float, tol_pct: float = 20.0) -> str:
    if a <= 0.0 and b <= 0.0:
        return "n/a"
    if a <= 0.0 or b <= 0.0:
        return "missing"
    rel = abs(a - b) / max(abs(a), abs(b)) * 100.0
    return "PASS" if rel <= tol_pct else f"DIFF {rel:.0f}%"


def _parse_ncu_details_table(text: str) -> dict[str, tuple[float, str]]:
    """Parse ``ncu --import ... --page details`` metric tables."""
    out: dict[str, tuple[float, str]] = {}
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.startswith("    ") or line.strip().startswith("-"):
            continue
        m = re.match(
            r"^\s{4}(.+?)\s{2,}([\w/%]+)\s+([\d,.\-eE+]+)\s*$",
            line,
        )
        if not m:
            continue
        name = m.group(1).strip()
        unit = m.group(2).strip()
        try:
            value = float(m.group(3).replace(",", ""))
        except ValueError:
            continue
        out[name] = (value, unit)
    return out


def _run_ncu_import(ncu_rep: Path) -> str:
    ncu = shutil.which("ncu")
    if not ncu:
        raise SystemExit("ncu not found on PATH")
    proc = subprocess.run(
        [
            ncu,
            "--import",
            str(ncu_rep),
            "--page",
            "details",
            "--print-units",
            "base",
            "--section",
            "SpeedOfLight",
            "--section",
            "SpeedOfLight_RooflineChart",
            "--section",
            "MemoryWorkloadAnalysis_Tables",
            "--section",
            "Occupancy",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and not proc.stdout:
        raise SystemExit(f"ncu --import failed: {proc.stderr.strip()}")
    return proc.stdout


def _run_ncu_csv(ncu_rep: Path) -> dict[str, float]:
    ncu = shutil.which("ncu")
    if not ncu:
        return {}
    proc = subprocess.run(
        [ncu, "--import", str(ncu_rep), "--page", "raw", "--csv", "--print-units", "base"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    rows = list(csv.reader(io.StringIO(proc.stdout)))
    if len(rows) < 3:
        return {}
    header, data = rows[0], rows[2]
    out: dict[str, float] = {}
    for key, val in zip(header, data):
        if not val:
            continue
        try:
            out[key] = float(str(val).replace(",", ""))
        except ValueError:
            continue
    return out


def _estimate_range_replay_count(cumulative_bytes: float, ncu_per_launch_bytes: float) -> int:
    if cumulative_bytes <= 0.0 or ncu_per_launch_bytes <= 0.0:
        return 0
    return max(1, int(round(cumulative_bytes / ncu_per_launch_bytes)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Scalene range profile vs Nsight Compute (GEMM)"
    )
    parser.add_argument("--scalene-json", type=Path, required=True)
    parser.add_argument("--ncu-rep", type=Path, required=True)
    parser.add_argument("--hot-line", type=int, default=37)
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="profile loop iterations (for per-launch GPU time only; not for bytes)",
    )
    parser.add_argument("--bytes-tol-pct", type=float, default=25.0)
    args = parser.parse_args()

    profile = json.loads(args.scalene_json.read_text(encoding="utf-8"))
    hot = _line_by_lineno(profile, args.hot_line)
    if not hot:
        raise SystemExit(f"hot line {args.hot_line} not found in {args.scalene_json}")

    ncu_text = _run_ncu_import(args.ncu_rep)
    ncu = _parse_ncu_details_table(ncu_text)
    ncu_csv = _run_ncu_csv(args.ncu_rep)

    ncu_dram_bytes = (
        ncu_csv.get("dram__bytes_read.sum", 0.0) + ncu_csv.get("dram__bytes_write.sum", 0.0)
    )
    if ncu_dram_bytes <= 0.0:
        ncu_dram_bytes = ncu_csv.get("dram__bytes.sum", 0.0)

    scalene_bytes_cumulative = float(hot.get("n_gpu_dram_bytes", 0) or 0)
    replay_count = int(hot.get("n_gpu_range_replay_count", 0) or 0)
    if replay_count <= 0:
        replay_count = _estimate_range_replay_count(scalene_bytes_cumulative, ncu_dram_bytes)
    scalene_bytes_per_replay = (
        scalene_bytes_cumulative / replay_count if replay_count > 0 else 0.0
    )

    scalene_ai = float(hot.get("n_gpu_arithmetic_intensity", 0) or 0)
    scalene_ai_src = str(hot.get("n_gpu_ai_source", "") or "")
    scalene_precision = str(hot.get("gpu_counter_precision", "") or "")
    scalene_bw = float(hot.get("n_gpu_dram_bw_pct", 0) or 0)
    scalene_sm = float(hot.get("n_gpu_flops_pct", 0) or 0)
    sm_label = f"{scalene_sm:.1f}%"
    if scalene_sm > 0 and scalene_ai_src == "sass_static":
        sm_label += " (gemm_static est.)"
    elif scalene_sm > 0:
        sm_label += " (elapsed PM)"
    else:
        sm_label = "— (missing)"
    scalene_tc = float(hot.get("n_gpu_tensor_core_pct", 0) or 0)
    scalene_bound = str(hot.get("gpu_bottleneck", "") or "")
    pm_mode = profile.get("gpu_pm_mode", "")

    kernel_sec = float(hot.get("n_gpu_kernel_time_sec", 0) or 0)
    per_launch_ms = (kernel_sec / args.iters * 1000.0) if args.iters > 0 else 0.0

    ncu_dram_elapsed = ncu.get("DRAM Throughput", (0.0, "%"))[0]
    if ncu_dram_elapsed <= 0.0:
        ncu_dram_elapsed = ncu_csv.get(
            "dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0
        )
    ncu_sm = ncu.get("Compute (SM) Throughput", (0.0, "%"))[0]
    if ncu_sm <= 0.0:
        ncu_sm = ncu_csv.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", 0.0)
    ncu_duration_ms = ncu.get("Duration", (0.0, "ns"))[0] / 1e6
    if ncu_duration_ms <= 0.0:
        ncu_duration_ms = ncu_csv.get("gpu__time_duration.sum", 0.0) / 1e6

    naive_gemm_flops = 2.0 * float(GEMM_SIZE**3)
    ncu_ai = (naive_gemm_flops / ncu_dram_bytes) if ncu_dram_bytes > 0.0 else 0.0

    ncu_tc = ncu_csv.get(
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    if ncu_tc <= 0.0:
        ncu_tc = ncu_csv.get(
            "sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed", 0.0
        )

    bytes_match = _pct_agreement(
        scalene_bytes_per_replay, ncu_dram_bytes, args.bytes_tol_pct
    )
    ai_match = "different defs"
    if scalene_ai_src == "sass_static" and ncu_ai > 0.0:
        ai_match = _pct_agreement(scalene_ai, ncu_ai, 15.0)
    elif scalene_ai_src == "inst_instruction_proxy":
        ai_match = "inst proxy (not FLOPs)"

    print("=== Scalene range vs Nsight Compute (GEMM) ===")
    print(f"Scalene JSON:  {args.scalene_json}")
    print(f"Nsight report: {args.ncu_rep}")
    print(
        f"Hot line:      {args.hot_line}  "
        f"(gpu_pm_mode={pm_mode!r}, precision={scalene_precision!r})"
    )
    print()

    rows = [
        (
            "Per-launch GPU time",
            f"{per_launch_ms:.2f} ms (all {args.iters} iters)",
            f"{ncu_duration_ms:.2f} ms (1 replay)",
            _pct_agreement(per_launch_ms, ncu_duration_ms, 15.0),
        ),
        (
            "DRAM bytes (per replay)",
            f"{scalene_bytes_per_replay / 1e6:.2f} MB",
            f"{ncu_dram_bytes / 1e6:.2f} MB",
            bytes_match,
        ),
        (
            "DRAM bytes (range cumulative)",
            f"{scalene_bytes_cumulative / 1e6:.0f} MB (~{replay_count} replays)",
            f"{ncu_dram_bytes / 1e6:.2f} MB x {replay_count} replays",
            "see per-replay row",
        ),
        (
            "DRAM throughput %",
            f"{scalene_bw:.1f}% (range bytes/time)",
            f"{ncu_dram_elapsed:.1f}% (SOL elapsed)",
            _pct_agreement(scalene_bw, ncu_dram_elapsed, 25.0)
            if scalene_bw > 0 and ncu_dram_elapsed > 0
            else "different metric",
        ),
        (
            "SM / compute throughput %",
            sm_label,
            f"{ncu_sm:.1f}% (elapsed)",
            _pct_agreement(scalene_sm, ncu_sm, 20.0) if scalene_sm > 0 else "missing",
        ),
        (
            "Tensor-core throughput %",
            f"{scalene_tc:.1f}%" if scalene_tc > 0 else "— (missing)",
            f"{ncu_tc:.1f}%" if ncu_tc > 0 else "see ncu GUI",
            _pct_agreement(scalene_tc, ncu_tc, 30.0)
            if scalene_tc > 0 and ncu_tc > 0
            else "n/a",
        ),
        (
            "Arithmetic intensity",
            f"{scalene_ai:.1f} ({scalene_ai_src})",
            f"{ncu_ai:.0f} (naive 2N³/bytes)" if ncu_ai > 0 else "—",
            ai_match,
        ),
        (
            "Bound label",
            scalene_bound or "(blank/uncertain)",
            "compute-heavy" if ncu_sm > ncu_dram_elapsed else "mixed",
            "heuristic",
        ),
    ]

    col_w = max(len(r[0]) for r in rows)
    print(f"{'Metric':<{col_w}}  {'Scalene range':<36} {'Nsight':<28} {'Match'}")
    print("-" * (col_w + 76))
    for metric, scalene_val, ncu_val, match in rows:
        print(f"{metric:<{col_w}}  {scalene_val:<36} {ncu_val:<28} {match}")

    print()
    print("Interpretation:")
    print("  - Range bytes are summed across kernel REPLAYS (~4+ paired samples),")
    print("    not across all profile loop iterations. Compare per-replay, not /iters.")
    print("  - Kernel timing uses Activity API across all iterations — that row is valid.")
    if scalene_ai_src == "sass_static" and ai_match == "PASS":
        print("  - sass_static AI agrees with naive Nsight GEMM AI (2N^3 / DRAM bytes).")
    if scalene_sm <= 0.0:
        print(
            "  - SM/TC %: Ada WDDM range replay often cannot schedule SM elapsed PM "
            "(30 flushes tried). GEMM static estimate used when SCALENE_GPU_GEMM_SIZE is set."
        )
    elif scalene_ai_src == "sass_static":
        print(
            "  - SM % from gemm_static estimate (2N^3 / kernel_time / peak FP32) when "
            "range SM elapsed PM is unavailable on Ada."
        )
    if not scalene_bound:
        print("  - Bound blank is expected without WAIT_FOR_BOUND on Ada consumer GEMM.")
    if bytes_match == "PASS":
        print("  - Per-replay DRAM bytes agree with Nsight — range byte counters look sane.")
    elif bytes_match.startswith("DIFF"):
        print("  - Per-replay DRAM bytes diverge — investigate range replay merge or counter units.")


if __name__ == "__main__":
    main()
