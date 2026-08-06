"""Compare Scalene CUPTI profile JSON with an Nsight Compute (.ncu-rep) report.

Usage (admin PowerShell, after profiling the same workload):

    # 1) Scalene multipass on cupti_bench hot line 37
    python -m scalene run --gpu --gpu-pm-multipass --no-browser ^
        -o %TEMP%\\nsight-pair\\scalene.json test\\cupti_bench.py

    # 2) Nsight on one cutlass GEMM kernel (skip warmup)
    set SCALENE_CUPTI_SKIP_WARMUP=1
    ncu --section SpeedOfLight --section SpeedOfLight_RooflineChart ^
        --section MemoryWorkloadAnalysis_Tables --launch-count 1 ^
        --kernel-name-base demangled --kernel-name regex:.*gemm.* ^
        --export %TEMP%\\nsight-pair\\gemm.ncu-rep python test\\cupti_bench.py

    # 3) Compare
    python test/compare_nsight_scalene.py ^
        --scalene-json %TEMP%\\nsight-pair\\scalene.json ^
        --ncu-rep %TEMP%\\nsight-pair\\gemm.ncu-rep ^
        --hot-line 37 --iters 200

Requires ``ncu`` on PATH for ``--ncu-rep``.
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

REPO = Path(__file__).resolve().parent.parent
GEMM_SIZE = 4096  # cupti_bench.py default SIZE


def _line_by_lineno(profile: dict[str, Any], lineno: int) -> dict[str, Any]:
    for fdata in profile.get("files", {}).values():
        for line in fdata.get("lines", []):
            if int(line.get("lineno", -1)) == lineno:
                return line
    return {}


def _parse_ncu_details_table(text: str) -> dict[str, tuple[float, str]]:
    """Parse ``ncu --import ... --page details`` metric tables."""
    out: dict[str, tuple[float, str]] = {}
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.startswith("    ") or line.strip().startswith("-"):
            continue
        # "    Duration                         ns         5,478,752"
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


def _run_ncu_import(ncu_rep: Path, sections: list[str]) -> str:
    ncu = shutil.which("ncu")
    if not ncu:
        raise SystemExit("ncu not found on PATH")
    cmd = [ncu, "--import", str(ncu_rep), "--page", "details", "--print-units", "base"]
    for sec in sections:
        cmd.extend(["--section", sec])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and not proc.stdout:
        raise SystemExit(f"ncu --import failed: {proc.stderr.strip()}")
    return proc.stdout


def _run_ncu_csv(ncu_rep: Path) -> dict[str, float]:
    """Return counter map from ``ncu --import ... --page raw --csv`` (row 0/1/2)."""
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


def _parse_roofline_inf(text: str) -> Optional[float]:
    """Parse 'achieved NN% of this device's FP32 peak' from roofline INF block."""
    m = re.search(r"achieved\s+([\d.]+)\s*%\s+of this device's FP32 peak", text)
    if not m:
        return None
    return float(m.group(1))


def _pct_agreement(a: float, b: float, tol_pct: float = 20.0) -> str:
    if a <= 0.0 and b <= 0.0:
        return "n/a"
    if a <= 0.0 or b <= 0.0:
        return "different scale"
    rel = abs(a - b) / max(abs(a), abs(b)) * 100.0
    return "PASS" if rel <= tol_pct else f"DIFF {rel:.0f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Scalene JSON vs Nsight Compute report")
    parser.add_argument("--scalene-json", type=Path, required=True)
    parser.add_argument("--ncu-rep", type=Path, required=True)
    parser.add_argument("--hot-line", type=int, default=37)
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="profiled loop iterations in cupti_bench.py (for per-launch ms)",
    )
    args = parser.parse_args()

    profile = json.loads(args.scalene_json.read_text(encoding="utf-8"))
    hot = _line_by_lineno(profile, args.hot_line)
    if not hot:
        raise SystemExit(f"hot line {args.hot_line} not found in {args.scalene_json}")

    sections = [
        "SpeedOfLight",
        "SpeedOfLight_RooflineChart",
        "MemoryWorkloadAnalysis_Tables",
        "Occupancy",
    ]
    ncu_text = _run_ncu_import(args.ncu_rep, sections)
    ncu = _parse_ncu_details_table(ncu_text)
    ncu_csv = _run_ncu_csv(args.ncu_rep)
    ncu_fp32_peak_pct = _parse_roofline_inf(ncu_text)

    kernel_sec = float(hot.get("n_gpu_kernel_time_sec", 0) or 0)
    scalene_per_launch_ms = (kernel_sec / args.iters * 1000.0) if args.iters > 0 else 0.0
    ncu_duration_ms = ncu.get("Duration", (0.0, "ns"))[0] / 1e6
    if ncu_duration_ms <= 0.0 and "gpu__time_duration.sum" in ncu_csv:
        ncu_duration_ms = ncu_csv["gpu__time_duration.sum"] / 1e6

    scalene_bw = float(hot.get("n_gpu_dram_bw_pct", 0) or 0)
    scalene_flop = float(hot.get("n_gpu_flops_pct", 0) or 0)
    scalene_ai = float(hot.get("n_gpu_arithmetic_intensity", 0) or 0)
    scalene_ai_src = str(hot.get("n_gpu_ai_source", "") or "")
    scalene_bound = str(hot.get("gpu_bottleneck", "") or "")
    pm_mode = profile.get("gpu_pm_mode", "")

    ncu_dram_elapsed = ncu.get("DRAM Throughput", (0.0, "%"))[0]
    ncu_sm = ncu.get("Compute (SM) Throughput", (0.0, "%"))[0]
    ncu_mem = ncu.get("Memory Throughput", (0.0, "%"))[0]
    ncu_occ = ncu.get("Achieved Occupancy", (0.0, "%"))[0]

    dram_bytes = (
        ncu_csv.get("dram__bytes_read.sum", 0.0)
        + ncu_csv.get("dram__bytes_write.sum", 0.0)
    )
    naive_gemm_flops = 2.0 * float(GEMM_SIZE**3)
    naive_ai = (naive_gemm_flops / dram_bytes) if dram_bytes > 0.0 else 0.0

    ncu_ai_note = "roofline chart is visual in GUI; no scalar AI in CLI export"
    ncu_ai_display = ncu_ai_note
    if ncu_fp32_peak_pct is not None:
        ncu_ai_display = f"FP32 peak {ncu_fp32_peak_pct:.0f}% (roofline INF)"
    if dram_bytes > 0.0:
        ncu_ai_display += f"; naive GEMM AI {naive_ai:.0f} FLOP/byte @ {dram_bytes/1e9:.3f} GB DRAM"

    print("=== Scalene vs Nsight (cupti_bench GEMM) ===")
    print(f"Scalene JSON:  {args.scalene_json}")
    print(f"Nsight report: {args.ncu_rep}")
    print(f"Hot line:      {args.hot_line}  (gpu_pm_mode={pm_mode!r})")
    print()

    rows = [
        (
            "Per-launch GPU time",
            f"{scalene_per_launch_ms:.2f} ms",
            f"{ncu_duration_ms:.2f} ms",
            _pct_agreement(scalene_per_launch_ms, ncu_duration_ms, 15.0),
            "Scalene: line kernel ms / iters; Nsight: one cutlass launch",
        ),
        (
            "Total hot-line GPU ms",
            f"{kernel_sec * 1000:.1f} ms",
            f"{ncu_duration_ms:.2f} ms (x1 launch)",
            "n/a",
            f"Scalene aggregates {args.iters} synced iterations",
        ),
        (
            "DRAM throughput %",
            f"{scalene_bw:.1f}%",
            f"{ncu_dram_elapsed:.1f}% (SOL elapsed)",
            "see note",
            "Scalene uses dram__throughput pct_of_peak_sustained_active; "
            "Nsight SOL uses elapsed — not directly comparable",
        ),
        (
            "SM / compute throughput %",
            f"{scalene_flop:.1f}% (FLOP% col)",
            f"{ncu_sm:.1f}%",
            "directional",
            "Scalene FLOP% may be occupancy proxy on Ada multipass",
        ),
        (
            "Memory throughput % (Nsight)",
            "—",
            f"{ncu_mem:.1f}%",
            "n/a",
            "No direct Scalene column",
        ),
        (
            "Achieved occupancy",
            f"{scalene_flop:.1f}% (FLOP% proxy)" if scalene_flop > 0 else "—",
            f"{ncu_occ:.1f}%",
            _pct_agreement(scalene_flop, ncu_occ, 5.0) if scalene_flop > 0 else "n/a",
            "On Ada multipass, Scalene FLOP% often tracks occupancy",
        ),
        (
            "Arithmetic intensity",
            f"{scalene_ai:.2f} ({scalene_ai_src})",
            ncu_ai_display,
            "different defs",
            "Scalene ~AI is roofline-estimated; Nsight naive AI uses 2N^3/DRAM bytes",
        ),
        (
            "Bound / roofline hint",
            scalene_bound or "(none/uncertain)",
            "compute-heavy" if ncu_sm > ncu_dram_elapsed else "mixed",
            "heuristic",
            "Empty Scalene bound = occupancy proxy only; Nsight SOL uses elapsed SM vs DRAM",
        ),
    ]

    col_w = max(len(r[0]) for r in rows)
    print(f"{'Metric':<{col_w}}  {'Scalene':<28} {'Nsight':<28} {'Match':<12} Notes")
    print("-" * (col_w + 80))
    for metric, scalene_val, ncu_val, match, note in rows:
        print(f"{metric:<{col_w}}  {scalene_val:<28} {ncu_val:<28} {match:<12} {note}")

    print()
    print("Interpretation:")
    print("  - Nsight uses --launch-count 1: only ONE gemm kernel is replay-profiled.")
    print("    Extra cupti_bench iterations do not improve Nsight; they only add wall time.")
    print("  - Kernel timing is the strongest agreement test (expect within ~10-15%).")
    print("  - Occupancy: compare Nsight Achieved Occupancy to Scalene FLOP% on Ada.")
    print("  - BW% differs by counter definition (Scalene active vs Nsight SOL elapsed).")
    print("  - Scalene estimated_roofline AI (~5.7) is NOT naive 2N^3/bytes (~347).")
    print("    Open the .ncu-rep GUI roofline chart for visual bound classification.")


if __name__ == "__main__":
    main()
