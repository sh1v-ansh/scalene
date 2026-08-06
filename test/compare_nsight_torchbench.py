"""Compare Scalene TorchBench profiles with optional Nsight Compute data.

Focus: line attribution, function rollup, and whether optimization hints are
actionable for a programmer or LLM (not single-kernel SOL parity on full models).

Usage:

    python test/compare_nsight_torchbench.py \\
        --scalene-json OUT/resnet50-mp.json \\
        --script resnet50_infer.py \\
        --hot-line 33 --iters 80

With Nsight (optional, one dominant kernel for SOL reference):

    python test/compare_nsight_torchbench.py \\
        --scalene-json OUT/resnet50-mp.json \\
        --ncu-rep OUT/resnet.ncu-rep \\
        --script resnet50_infer.py --hot-line 33 --iters 80
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

WORKLOAD_DIR = "cupti_torchbench"


def _find_script_file(profile: dict[str, Any], script: str) -> Optional[str]:
    for key in profile.get("files", {}):
        norm = key.replace("\\", "/")
        if norm.endswith(f"{WORKLOAD_DIR}/{script}") or norm.endswith(script):
            return key
    return None


def _line_by_lineno(fdata: dict[str, Any], lineno: int) -> dict[str, Any]:
    for line in fdata.get("lines", []):
        if int(line.get("lineno", -1)) == lineno:
            return line
    return {}


def _function_by_lineno(fdata: dict[str, Any], lineno: int) -> dict[str, Any]:
    for fn in fdata.get("functions", []):
        if int(fn.get("lineno", -1)) == lineno:
            return fn
    return {}


def _ranked_lines(fdata: dict[str, Any], *, min_lineno: int = 15) -> list[tuple[int, dict[str, Any]]]:
    ranked: list[tuple[int, dict[str, Any]]] = []
    for line in fdata.get("lines", []):
        ln = int(line.get("lineno", -1))
        kt = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
        if kt > 0.0 and ln >= min_lineno:
            ranked.append((ln, line))
    ranked.sort(key=lambda x: -float(x[1].get("n_gpu_kernel_time_sec", 0) or 0))
    return ranked


def _pct_agreement(a: float, b: float, tol_pct: float) -> str:
    if a <= 0.0 or b <= 0.0:
        return "n/a"
    rel = abs(a - b) / max(a, b) * 100.0
    return "PASS" if rel <= tol_pct else f"~{rel:.0f}% off"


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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and not proc.stdout:
        raise SystemExit(f"ncu --import failed: {proc.stderr.strip()}")
    return proc.stdout


def _parse_ncu_details(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in text.splitlines():
        m = re.match(r"^\s{4}(.+?)\s{2,}([\w/%]+)\s+([\d,.\-eE+]+)\s*$", raw.rstrip())
        if not m:
            continue
        try:
            out[m.group(1).strip()] = float(m.group(3).replace(",", ""))
        except ValueError:
            continue
    return out


def _optimization_decisions(
    hot: dict[str, Any],
    *,
    attribution_ok: bool,
    function_ai_ok: bool,
) -> list[str]:
    bound = str(hot.get("gpu_bottleneck", "") or "")
    ai_src = str(hot.get("n_gpu_ai_source", "") or "")
    kernel_ms = float(hot.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
    lines: list[str] = []

    if not attribution_ok:
        lines.append("DO NOT optimize yet: hot GPU line is not the expected forward pass.")
    elif kernel_ms > 100.0:
        lines.append("SAFE: Focus optimization on the hottest user-code line (GPU ms is significant).")
    else:
        lines.append("CAUTION: Low GPU ms on hot line; increase ITERS or check attribution.")

    if bound == "sync":
        lines.append("SAFE: Reduce cuda.synchronize() / batch work (sync-bound signal).")
    elif bound == "launch":
        lines.append("SAFE: Fuse kernels or increase batch size (launch-bound signal).")
    elif not bound:
        flop = float(hot.get("n_gpu_flops_pct", 0) or 0)
        if float(hot.get("n_gpu_dram_bw_pct", 0) or 0) > 0 and flop <= 0:
            lines.append(
                "DO NOT decide mem vs compute: multipass incomplete (BW% only) or FLOP% missing."
            )
            lines.append("NEXT: increase CUPTI_TB_ITERS (~40+) or SCALENE_GPU_PM_MULTIPASS_INTERVAL_MS.")
        else:
            lines.append(
                "DO NOT decide mem vs compute from bound alone (blank = uncertain on Ada multipass)."
            )
        lines.append("NEXT: --gpu-pm-precise=hot --gpu-pm-precise-from-profile=... or ncu on top kernels.")
    elif bound in ("memory", "compute"):
        if ai_src == "estimated_roofline":
            lines.append(
                f"CAUTION: bound={bound!r} with estimated AI only; confirm with range or ncu before dtype/tile changes."
            )
        else:
            lines.append(f"REVIEW: bound={bound!r} with ai_source={ai_src!r}.")

    if ai_src == "inst_instruction_proxy":
        lines.append("DO NOT treat AI as FLOPs (inst_executed proxy on conv/attention).")
    elif ai_src == "estimated_roofline":
        lines.append("CAUTION: AI~ is directional magnitude, not Nsight roofline AI.")

    if not function_ai_ok:
        lines.append("GUI/function view: verify AI column after rebuild (rollup requires device peaks).")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalene TorchBench vs Nsight / decision guide")
    parser.add_argument("--scalene-json", type=Path, required=True)
    parser.add_argument("--script", default="resnet50_infer.py")
    parser.add_argument("--hot-line", type=int, default=33)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--ncu-rep", type=Path, default=None)
    args = parser.parse_args()

    profile = json.loads(args.scalene_json.read_text(encoding="utf-8"))
    fname = _find_script_file(profile, args.script)
    if fname is None:
        raise SystemExit(f"script {args.script!r} not found in profile")

    fdata = profile["files"][fname]
    hot = _line_by_lineno(fdata, args.hot_line)
    if not hot:
        raise SystemExit(f"hot line {args.hot_line} not found in {args.script}")

    ranked = _ranked_lines(fdata)
    top_ln, top_line = ranked[0] if ranked else (0, {})
    attribution_ok = top_ln == args.hot_line

    # Function rollup: step() starts at line 30 in resnet50_infer.py
    fn_entry = _function_by_lineno(fdata, 30)
    if not fn_entry:
        for fn in fdata.get("functions", []):
            if str(fn.get("line", "")) == "step":
                fn_entry = fn
                break

    hot_kt = float(hot.get("n_gpu_kernel_time_sec", 0) or 0)
    per_iter_ms = (hot_kt / args.iters * 1000.0) if args.iters > 0 else 0.0

    print(f"=== Scalene TorchBench analysis: {args.script} ===")
    print(f"JSON:       {args.scalene_json}")
    print(f"PM mode:    {profile.get('gpu_pm_mode', '')}")
    print(f"Hot line:   {args.hot_line}  (attribution top line: {top_ln})")
    print()

    print("--- Line attribution (user code, lineno >= 15) ---")
    for ln, line in ranked[:5]:
        kms = float(line.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
        src = line.get("line", "")[:60]
        mark = " <-- expected hot" if ln == args.hot_line else ""
        print(f"  line {ln:3d}: {kms:8.0f} ms GPU  {src!r}{mark}")
    print(f"  Attribution: {'PASS' if attribution_ok else 'CHECK (top line != expected hot)'}")
    print()

    def _fmt_line(label: str, row: dict[str, Any]) -> None:
        kms = float(row.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
        print(
            f"  {label}: GPUms={kms:.0f} BW%={row.get('n_gpu_dram_bw_pct', 0):.1f} "
            f"FLOP%={row.get('n_gpu_flops_pct', 0):.1f} "
            f"AI={float(row.get('n_gpu_arithmetic_intensity', 0) or 0):.2f} "
            f"({row.get('n_gpu_ai_source', '')}) bound={row.get('gpu_bottleneck', '')!r}"
        )

    print("--- Hot line vs function rollup ---")
    _fmt_line(f"line {args.hot_line}", hot)
    function_ai_ok = True
    if fn_entry:
        _fmt_line(f"function {fn_entry.get('line', 'step')}", fn_entry)
        fn_ai = float(fn_entry.get("n_gpu_arithmetic_intensity", 0) or 0)
        line_ai = float(hot.get("n_gpu_arithmetic_intensity", 0) or 0)
        function_ai_ok = fn_ai > 0.0 or line_ai <= 0.0
        if line_ai > 0.0 and fn_ai <= 0.0:
            print("  Function AI missing but line AI present (rollup bug if persists after fix).")
    else:
        print("  (no function entry found for step)")
    print(f"  Per-iter GPU ms on hot line: {per_iter_ms:.2f} ms (@ {args.iters} iters)")
    print()

    if args.ncu_rep is not None:
        print("--- Nsight (single replayed kernel — not full forward) ---")
        ncu_text = _run_ncu_import(args.ncu_rep)
        ncu = _parse_ncu_details(ncu_text)
        ncu_ms = ncu.get("Duration", 0.0) / 1e6 if ncu.get("Duration") else 0.0
        ncu_sm = ncu.get("Compute (SM) Throughput", 0.0)
        ncu_dram = ncu.get("DRAM Throughput", 0.0)
        ncu_occ = ncu.get("Achieved Occupancy", 0.0)
        scalene_flop = float(hot.get("n_gpu_flops_pct", 0) or 0)
        print(f"  Nsight kernel duration:     {ncu_ms:.3f} ms (one kernel launch)")
        print(f"  Scalene per-iter forward: {per_iter_ms:.2f} ms (all kernels on hot line)")
        print(f"  Note: full ResNet forward = many kernels; do not expect ms equality.")
        if ncu_occ > 0.0:
            print(
                f"  Occupancy: Scalene FLOP% {scalene_flop:.1f} vs Nsight {ncu_occ:.1f}  "
                f"{_pct_agreement(scalene_flop, ncu_occ, 5.0)}"
            )
        else:
            print(
                "  Occupancy: not in ncu SOL export for this kernel "
                "(FLOP% on conv workloads is often not occupancy proxy)"
            )
        if ncu_sm > 0.0 and ncu_dram > 0.0:
            print(f"  Nsight SOL SM:DRAM elapsed: {ncu_sm:.1f}% : {ncu_dram:.1f}%")
        print()

    print("--- Optimization decisions (programmer / LLM) ---")
    for line in _optimization_decisions(
        hot,
        attribution_ok=attribution_ok,
        function_ai_ok=function_ai_ok,
    ):
        print(f"  * {line}")
    print()
    print("Full model SOL roofline: use ncu on top 3 kernels by time, not multipass bound alone.")


if __name__ == "__main__":
    main()
