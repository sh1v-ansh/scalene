"""Compare Scalene PM multipass, range, and Nsight Compute on realistic workloads.

Runs are orchestrated by ``compare_three_tiers.ps1`` (multipass → range → ncu).
This module loads the three artifacts and prints a side-by-side table plus a
reliability summary for each metric tier.

Usage (single workload, after profiles exist)::

    python test/compare_three_tiers.py \\
        --workload resnet50 \\
        --out-dir %TEMP%\\scalene-three-tier-... \\
        --iters 80

Matrix summary (all workloads in an output directory)::

    python test/compare_three_tiers.py --out-dir %TEMP%\\scalene-three-tier-... --matrix
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))

from compare_nsight_range import (  # noqa: E402
    _estimate_range_replay_count,
    _parse_ncu_details_table,
    _pct_agreement,
    _run_ncu_csv,
    _run_ncu_import,
)
from three_tier_workloads import (  # noqa: E402
    WORKLOAD_DIR,
    WorkloadSpec,
    workload_by_name,
    workloads_for_run,
)


def _find_script_file(
    profile: dict[str, Any], script_base: str, *, workload_dir: str = WORKLOAD_DIR
) -> Optional[str]:
    for key in profile.get("files", {}):
        norm = key.replace("\\", "/")
        if workload_dir and norm.endswith(f"{workload_dir}/{script_base}"):
            return key
        if norm.endswith(script_base):
            return key
    return None


def _line_in_profile(
    profile: dict[str, Any], lineno: int, script_base: str
) -> dict[str, Any]:
    fname = _find_script_file(profile, script_base)
    if fname is None:
        return {}
    for line in profile["files"][fname].get("lines", []):
        if int(line.get("lineno", -1)) == lineno:
            return line
    return {}


def _ranked_user_lines(
    profile: dict[str, Any], script_base: str, *, min_lineno: int = 15
) -> list[tuple[int, dict[str, Any]]]:
    fname = _find_script_file(profile, script_base)
    if fname is None:
        return []
    ranked: list[tuple[int, dict[str, Any]]] = []
    for line in profile["files"][fname].get("lines", []):
        ln = int(line.get("lineno", -1))
        kt = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
        if kt > 0.0 and ln >= min_lineno:
            ranked.append((ln, line))
    ranked.sort(key=lambda x: -float(x[1].get("n_gpu_kernel_time_sec", 0) or 0))
    return ranked


def _discover_hot_line(profile: dict[str, Any], script_base: str) -> int:
    ranked = _ranked_user_lines(profile, script_base)
    if not ranked:
        return 0
    return ranked[0][0]


@dataclass
class TierSnapshot:
    """Metrics extracted from one Scalene profile tier on the hot line."""

    label: str
    pm_mode: str
    precision: str
    kernel_ms_per_iter: float
    dram_bw_pct: float
    sm_pct: float
    tc_pct: float
    ai: float
    ai_src: str
    bound: str
    dram_bytes_cumulative: float
    dram_bytes_per_replay: float
    range_replays: int
    dram_bytes_estimated: bool = False
    sm_note: str = ""
    tc_underutilized: bool = False


def _bytes_from_line(
    row: dict[str, Any], *, ncu_dram_bytes: float
) -> tuple[float, float, int, bool]:
    """Extract cumulative/per-replay DRAM bytes and replay count from a profile line."""
    cumulative = float(row.get("n_gpu_dram_bytes", 0) or 0)
    per_replay = float(row.get("n_gpu_dram_bytes_per_replay", 0) or 0)
    estimated = bool(row.get("n_gpu_dram_bytes_estimated", False))
    replays = int(
        row.get("n_gpu_bytes_replay_count", 0)
        or row.get("n_gpu_range_replay_count", 0)
        or 0
    )
    if per_replay <= 0.0 and cumulative > 0.0:
        if replays <= 0 and ncu_dram_bytes > 0.0:
            replays = _estimate_range_replay_count(cumulative, ncu_dram_bytes)
        if replays > 0:
            per_replay = cumulative / float(replays)
    return cumulative, per_replay, replays, estimated


@dataclass
class NsightSnapshot:
    """Metrics from one Nsight Compute kernel replay."""

    kernel_ms: float
    dram_bw_pct: float
    sm_pct: float
    tc_pct: float
    dram_bytes: float
    naive_ai: float = 0.0


@dataclass
class WorkloadComparison:
    workload: WorkloadSpec
    hot_line: int
    iters: int
    attribution_ok: bool
    top_line: int
    pm: TierSnapshot
    rg: TierSnapshot
    ncu: Optional[NsightSnapshot]
    notes: list[str] = field(default_factory=list)


def _sm_label(row: dict[str, Any]) -> str:
    sm = float(row.get("n_gpu_flops_pct", 0) or 0)
    ai_src = str(row.get("n_gpu_ai_source", "") or "")
    if sm <= 0.0:
        return ""
    if ai_src == "sass_static":
        return "gemm_static est."
    flop = sm
    occ_proxy = float(row.get("n_gpu_flops_pct", 0) or 0)
    if ai_src == "estimated_roofline" and occ_proxy > 0:
        return "occ proxy"
    return "elapsed PM"


def _tier_from_profile(
    profile: dict[str, Any],
    *,
    script_base: str,
    hot_line: int,
    iters: int,
    label: str,
    ncu_dram_bytes: float,
) -> TierSnapshot:
    hot = _line_in_profile(profile, hot_line, script_base)
    kernel_sec = float(hot.get("n_gpu_kernel_time_sec", 0) or 0)
    per_iter_ms = (kernel_sec / iters * 1000.0) if iters > 0 else 0.0
    cumulative, per_replay, replays, estimated = _bytes_from_line(
        hot, ncu_dram_bytes=ncu_dram_bytes
    )
    sm_note = _sm_label(hot)
    return TierSnapshot(
        label=label,
        pm_mode=str(profile.get("gpu_pm_mode", "") or ""),
        precision=str(hot.get("gpu_counter_precision", "") or ""),
        kernel_ms_per_iter=per_iter_ms,
        dram_bw_pct=float(hot.get("n_gpu_dram_bw_pct", 0) or 0),
        sm_pct=float(hot.get("n_gpu_flops_pct", 0) or 0),
        tc_pct=float(hot.get("n_gpu_tensor_core_pct", 0) or 0),
        ai=float(hot.get("n_gpu_arithmetic_intensity", 0) or 0),
        ai_src=str(hot.get("n_gpu_ai_source", "") or ""),
        bound=str(hot.get("gpu_bottleneck", "") or ""),
        dram_bytes_cumulative=cumulative,
        dram_bytes_per_replay=per_replay,
        range_replays=replays,
        dram_bytes_estimated=estimated,
        sm_note=sm_note,
        tc_underutilized=bool(hot.get("n_gpu_tensor_core_underutilized", False)),
    )


def _nsight_from_rep(ncu_rep: Path, *, gemm_size: Optional[int]) -> NsightSnapshot:
    ncu_text = _run_ncu_import(ncu_rep)
    ncu = _parse_ncu_details_table(ncu_text)
    ncu_csv = _run_ncu_csv(ncu_rep)
    dram_bytes = (
        ncu_csv.get("dram__bytes_read.sum", 0.0) + ncu_csv.get("dram__bytes_write.sum", 0.0)
    )
    if dram_bytes <= 0.0:
        dram_bytes = ncu_csv.get("dram__bytes.sum", 0.0)
    dram_bw = ncu.get("DRAM Throughput", (0.0, "%"))[0] or ncu_csv.get(
        "dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    sm = ncu.get("Compute (SM) Throughput", (0.0, "%"))[0] or ncu_csv.get(
        "sm__throughput.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    tc = ncu_csv.get(
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", 0.0
    )
    if tc <= 0.0:
        tc = ncu_csv.get(
            "sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed", 0.0
        )
    duration_ms = ncu.get("Duration", (0.0, "ns"))[0] / 1e6
    if duration_ms <= 0.0:
        duration_ms = ncu_csv.get("gpu__time_duration.sum", 0.0) / 1e6
    naive_ai = 0.0
    if gemm_size and dram_bytes > 0:
        naive_ai = 2.0 * float(gemm_size**3) / dram_bytes
    return NsightSnapshot(
        kernel_ms=duration_ms,
        dram_bw_pct=dram_bw,
        sm_pct=sm,
        tc_pct=tc,
        dram_bytes=dram_bytes,
        naive_ai=naive_ai,
    )


def _fmt_bytes(value: float, *, estimated: bool = False) -> str:
    if value <= 0.0:
        return "—"
    text = f"{value / 1e6:.1f} MB"
    if estimated:
        text += " (est.)"
    return text


def _fmt_pct(value: float, note: str = "") -> str:
    if value <= 0.0:
        return "—"
    text = f"{value:.1f}%"
    if note:
        text += f" ({note})"
    return text


def _fmt_tc(value: float, *, underutil: bool = False) -> str:
    if value <= 0.0:
        return "—"
    text = f"{value:.1f}%"
    if underutil:
        text += " (low)"
    return text


def _fmt_tc_underutil(yes: bool, tc_pct: float) -> str:
    if tc_pct <= 0.0:
        return "—"
    return "YES" if yes else "no"


def _fmt_ai(value: float, src: str) -> str:
    if value <= 0.0 and not src:
        return "—"
    if src:
        return f"{value:.1f} ({src})" if value > 0 else f"— ({src})"
    return f"{value:.1f}"


def build_comparison(
    spec: WorkloadSpec,
    *,
    mp_json: Path,
    range_json: Path,
    ncu_rep: Optional[Path],
    hot_line: Optional[int],
    iters: int,
) -> WorkloadComparison:
    mp = json.loads(mp_json.read_text(encoding="utf-8"))
    rg = json.loads(range_json.read_text(encoding="utf-8"))
    ncu: Optional[NsightSnapshot] = None
    ncu_dram = 0.0
    if ncu_rep is not None and ncu_rep.is_file():
        ncu = _nsight_from_rep(ncu_rep, gemm_size=spec.gemm_size)
        ncu_dram = ncu.dram_bytes

    ranked = _ranked_user_lines(mp, spec.script_base)
    top_line = ranked[0][0] if ranked else 0
    resolved_hot = hot_line or _discover_hot_line(mp, spec.script_base) or spec.expected_hot_line
    attribution_ok = top_line == resolved_hot or top_line == spec.expected_hot_line

    pm = _tier_from_profile(
        mp,
        script_base=spec.script_base,
        hot_line=resolved_hot,
        iters=iters,
        label="PM multipass",
        ncu_dram_bytes=ncu_dram,
    )
    rg_tier = _tier_from_profile(
        rg,
        script_base=spec.script_base,
        hot_line=resolved_hot,
        iters=iters,
        label="Range (exact)",
        ncu_dram_bytes=ncu_dram,
    )

    notes: list[str] = []
    total_kernel_ms = pm.kernel_ms_per_iter * iters
    if spec.kind == "forward":
        notes.append(
            "Forward workload: Nsight replays one conv/GEMM kernel; Scalene hot line "
            "sums all kernels per iteration — kernel ms, bytes, and BW% will not match Nsight."
        )
        if rg_tier.range_replays > 10:
            notes.append(
                f"Range collected {rg_tier.range_replays} replays on this line (multi-kernel forward); "
                "bytes/BW are line aggregates, not single-kernel Nsight parity."
            )
    if not attribution_ok:
        notes.append(
            f"Attribution CHECK: top GPU line is {top_line}, comparing line {resolved_hot}."
        )
    if total_kernel_ms < spec.min_kernel_ms:
        notes.append(
            f"Low total GPU time ({total_kernel_ms:.0f} ms); increase ITERS "
            f"(min ~{spec.min_kernel_ms:.0f} ms total on hot line for stable PM)."
        )
    if pm.dram_bytes_estimated and pm.dram_bytes_per_replay > 0 and spec.kind == "gemm":
        notes.append(
            "PM bytes/AI use hybrid sass_static FLOPs with bytes estimated from PM DRAM throughput "
            "(dram__bytes.sum not collected in this multipass run)."
        )
    if spec.kind == "forward" and pm.dram_bytes_per_replay <= 0 and pm.dram_bw_pct <= 0:
        notes.append(
            "Forward line: PM bytes/BW/AI suppressed (multi-kernel aggregate; trust kernel ms only)."
        )

    return WorkloadComparison(
        workload=spec,
        hot_line=resolved_hot,
        iters=iters,
        attribution_ok=attribution_ok,
        top_line=top_line,
        pm=pm,
        rg=rg_tier,
        ncu=ncu,
        notes=notes,
    )


def _reliability_rows(cmp: WorkloadComparison) -> list[tuple[str, str, str, str]]:
    """Return (metric, pm_trust, range_trust, nsight_trust) rows."""
    spec = cmp.workload
    rows: list[tuple[str, str, str, str]] = []

    total_ms = cmp.pm.kernel_ms_per_iter * cmp.iters
    pm_ms = "high" if total_ms >= spec.min_kernel_ms else "low"
    rows.append(("GPU ms / iter", pm_ms, pm_ms, "kernel-only" if spec.kind == "forward" else "high"))

    if spec.kind == "gemm":
        pm_bw = "high" if cmp.pm.dram_bw_pct > 0 else "low"
        rg_bw = "high" if cmp.rg.dram_bw_pct > 0 else "low"
        ncu_bw = "high"
    else:
        pm_bw = "n/a (forward)"
        rg_bw = "n/a (forward)"
        ncu_bw = "single-kernel"
    rows.append(("DRAM BW%", pm_bw, rg_bw, ncu_bw))

    pm_sm = "occ proxy" if cmp.pm.sm_note == "occ proxy" else ("directional" if cmp.pm.sm_pct > 0 else "missing")
    rg_sm = "high" if cmp.rg.sm_note == "elapsed PM" else (
        "estimate" if cmp.rg.sm_note == "gemm_static est." else ("missing" if cmp.rg.sm_pct <= 0 else "directional")
    )
    rows.append(("SM / compute%", pm_sm, rg_sm, "high"))

    pm_tc = (
        "occ proxy"
        if cmp.pm.tc_pct > 0 and cmp.pm.sm_note == "occ proxy"
        else ("directional" if cmp.pm.tc_pct > 0 else "missing")
    )
    rg_tc = "high" if cmp.rg.tc_pct > 0 else "missing"
    ncu_tc = "single-kernel" if spec.kind == "forward" else "high"
    rows.append(("Tensor-core %", pm_tc, rg_tc, ncu_tc))
    tc_flag_pm = (
        "forward flag"
        if cmp.pm.tc_underutilized
        else ("no flag" if cmp.pm.tc_pct > 0 else "missing")
    )
    tc_flag_rg = (
        "forward flag"
        if cmp.rg.tc_underutilized
        else ("no flag" if cmp.rg.tc_pct > 0 else "missing")
    )
    rows.append(("TC underutilized?", tc_flag_pm, tc_flag_rg, "—"))

    if spec.kind == "gemm":
        if cmp.pm.ai_src == "sass_static":
            pm_ai = "high (hybrid)" if cmp.pm.dram_bytes_estimated else "high"
        elif cmp.pm.ai_src == "estimated_roofline":
            pm_ai = "directional"
        else:
            pm_ai = "missing"
        rg_ai = "high" if cmp.rg.ai_src == "sass_static" else "missing"
        ncu_ai = "high (naive)"
    else:
        pm_ai = "n/a" if cmp.pm.ai <= 0 else "directional"
        rg_ai = "high" if cmp.rg.ai_src in ("sass_static", "counters") else (
            "line-aggregate"
            if cmp.rg.ai_src == "estimated_roofline" and cmp.rg.ai > 0
            else (
                "proxy" if cmp.rg.ai_src == "inst_instruction_proxy" else "missing"
            )
        )
        ncu_ai = "n/a (multi-kernel)"
    rows.append(("Arithmetic intensity", pm_ai, rg_ai, ncu_ai))

    pm_bound = "missing" if not cmp.pm.bound else (
        "high"
        if spec.kind == "gemm"
        and cmp.pm.ai_src == "sass_static"
        and cmp.pm.bound in ("memory", "compute")
        else "uncertain"
    )
    rg_bound = "high" if cmp.rg.bound in ("memory", "compute") and cmp.rg.ai_src == "sass_static" else (
        "directional" if cmp.rg.bound else "missing"
    )
    rows.append(("Bound label", pm_bound, rg_bound, "heuristic"))

    if spec.kind == "gemm" and (
        cmp.pm.dram_bytes_per_replay > 0 or cmp.rg.dram_bytes_per_replay > 0
    ):
        pm_bytes = (
            "high (hybrid)"
            if cmp.pm.dram_bytes_per_replay > 0 and cmp.pm.dram_bytes_estimated
            else ("high" if cmp.pm.dram_bytes_per_replay > 0 else "n/a")
        )
        rows.append(("DRAM bytes / replay", pm_bytes, "high", "high"))
    elif spec.kind == "forward":
        rows.append(("DRAM bytes / replay", "n/a", "line-aggregate", "n/a"))

    return rows


def print_comparison(cmp: WorkloadComparison) -> None:
    spec = cmp.workload
    print(f"=== Three-tier comparison: {spec.name} ({spec.kind}) ===")
    print(f"Script:     {spec.script}")
    print(f"Hot line:   {cmp.hot_line}  (top attributed: {cmp.top_line})")
    print(f"Iters:      {cmp.iters}")
    print(
        f"Attribution: {'PASS' if cmp.attribution_ok else 'CHECK'}  "
        f"PM mode={cmp.pm.pm_mode!r}  Range precision={cmp.rg.precision!r}"
    )
    print(
        "Counters: CUPTI Profiler Host API (PM + range); Activity API for kernel timing."
    )
    print()

    ncu = cmp.ncu
    col = 18

    rows: list[tuple[str, str, str, str, str]] = []

    pm_ms = f"{cmp.pm.kernel_ms_per_iter:.2f} ms"
    rg_ms = f"{cmp.rg.kernel_ms_per_iter:.2f} ms"
    ncu_ms = f"{ncu.kernel_ms:.2f} ms" if ncu else "—"
    agree_ms = (
        _pct_agreement(cmp.rg.kernel_ms_per_iter, ncu.kernel_ms, 15.0)
        if ncu and spec.kind == "gemm"
        else ("scope differs" if ncu and spec.kind == "forward" else "n/a")
    )
    rows.append(("Kernel ms / iter", pm_ms, rg_ms, ncu_ms, agree_ms))

    bw_match = "—"
    if ncu and spec.kind == "gemm" and cmp.rg.dram_bw_pct > 0 and ncu.dram_bw_pct > 0:
        bw_match = _pct_agreement(cmp.rg.dram_bw_pct, ncu.dram_bw_pct, 25.0)
    elif ncu and spec.kind == "forward":
        bw_match = "scope differs"
    bw_note_rg = "bytes/time" if spec.kind == "gemm" else ""
    rows.append(
        (
            "DRAM BW %",
            _fmt_pct(cmp.pm.dram_bw_pct),
            _fmt_pct(cmp.rg.dram_bw_pct, bw_note_rg),
            _fmt_pct(ncu.dram_bw_pct, "SOL elapsed") if ncu else "—",
            bw_match,
        )
    )

    rows.append(
        (
            "SM / compute %",
            _fmt_pct(cmp.pm.sm_pct, cmp.pm.sm_note or "occ proxy"),
            _fmt_pct(cmp.rg.sm_pct, cmp.rg.sm_note or ""),
            _fmt_pct(ncu.sm_pct, "elapsed") if ncu else "—",
            _pct_agreement(cmp.rg.sm_pct, ncu.sm_pct, 25.0)
            if ncu and cmp.rg.sm_pct > 0 and ncu.sm_pct > 0
            else "missing",
        )
    )

    tc_match = "n/a"
    if ncu and cmp.rg.tc_pct > 0 and ncu.tc_pct > 0:
        tc_match = _pct_agreement(cmp.rg.tc_pct, ncu.tc_pct, 30.0)
    elif spec.kind == "gemm" and cmp.pm.tc_pct <= 0 and cmp.rg.tc_pct <= 0:
        tc_match = "n/a (SIMT)"
    rows.append(
        (
            "Tensor-core %",
            _fmt_tc(cmp.pm.tc_pct, underutil=cmp.pm.tc_underutilized),
            _fmt_tc(cmp.rg.tc_pct, underutil=cmp.rg.tc_underutilized),
            _fmt_pct(ncu.tc_pct) if ncu else "—",
            tc_match,
        )
    )
    rows.append(
        (
            "TC underutilized?",
            _fmt_tc_underutil(cmp.pm.tc_underutilized, cmp.pm.tc_pct),
            _fmt_tc_underutil(cmp.rg.tc_underutilized, cmp.rg.tc_pct),
            "—",
            "range vs PM" if cmp.pm.tc_underutilized != cmp.rg.tc_underutilized else "—",
        )
    )

    ncu_ai_str = (
        f"{ncu.naive_ai:.0f} (naive)" if ncu and ncu.naive_ai > 0 else ("—" if ncu else "—")
    )
    ai_agree = "—"
    if ncu and spec.kind == "gemm" and ncu.naive_ai > 0:
        if cmp.rg.ai_src == "sass_static":
            ai_agree = _pct_agreement(cmp.rg.ai, ncu.naive_ai, 15.0)
        elif cmp.pm.ai_src == "sass_static":
            ai_agree = _pct_agreement(cmp.pm.ai, ncu.naive_ai, 15.0)
    elif ncu and spec.kind == "forward":
        ai_agree = "scope differs"
    rows.append(
        (
            "Arithmetic intensity",
            _fmt_ai(cmp.pm.ai, cmp.pm.ai_src),
            _fmt_ai(cmp.rg.ai, cmp.rg.ai_src),
            ncu_ai_str,
            ai_agree,
        )
    )

    if (
        cmp.pm.dram_bytes_per_replay > 0
        or cmp.rg.dram_bytes_per_replay > 0
        or (ncu and ncu.dram_bytes > 0)
    ):
        bytes_match = "—"
        if spec.kind == "gemm" and ncu:
            if cmp.pm.dram_bytes_per_replay > 0 and ncu.dram_bytes > 0:
                bytes_match = _pct_agreement(
                    cmp.pm.dram_bytes_per_replay, ncu.dram_bytes, 25.0
                )
            elif cmp.rg.dram_bytes_per_replay > 0 and ncu.dram_bytes > 0:
                bytes_match = _pct_agreement(
                    cmp.rg.dram_bytes_per_replay, ncu.dram_bytes, 25.0
                )
        elif spec.kind == "forward" and ncu:
            bytes_match = "scope differs"
        rows.append(
            (
                "DRAM bytes / replay",
                _fmt_bytes(
                    cmp.pm.dram_bytes_per_replay,
                    estimated=cmp.pm.dram_bytes_estimated,
                ),
                _fmt_bytes(cmp.rg.dram_bytes_per_replay),
                _fmt_bytes(ncu.dram_bytes) if ncu else "—",
                bytes_match,
            )
        )

    rows.append(
        (
            "Bound label",
            cmp.pm.bound or "(blank)",
            cmp.rg.bound or "(blank)",
            "SM>DRAM" if ncu and ncu.sm_pct > ncu.dram_bw_pct else ("—" if not ncu else "mixed"),
            "heuristic",
        )
    )

    metric_w = max(len(r[0]) for r in rows)
    print(f"{'Metric':<{metric_w}}  {'PM multipass':<{col}} {'Range':<{col}} {'Nsight':<{col}} Match")
    print("-" * (metric_w + col * 3 + 12))
    for metric, pm_v, rg_v, ncu_v, match in rows:
        print(f"{metric:<{metric_w}}  {pm_v:<{col}} {rg_v:<{col}} {ncu_v:<{col}} {match}")

    print()
    print("Reliability (what to trust for optimization hints):")
    rel_w = max(len(r[0]) for r in _reliability_rows(cmp))
    print(f"{'Metric':<{rel_w}}  {'PM':<14} {'Range':<14} {'Nsight'}")
    print("-" * (rel_w + 32))
    for metric, pm_t, rg_t, ncu_t in _reliability_rows(cmp):
        print(f"{metric:<{rel_w}}  {pm_t:<14} {rg_t:<14} {ncu_t}")

    if cmp.notes:
        print()
        print("Notes:")
        for note in cmp.notes:
            print(f"  - {note}")


def print_matrix(comparisons: list[WorkloadComparison]) -> None:
    print("=== Three-tier matrix summary ===")
    print()
    header = (
        f"{'Workload':<14} {'Line':>4}  {'PM BW%':>7} {'Rg BW%':>7} {'Nc BW%':>7}  "
        f"{'Rg TC%':>6} {'TC low':>6}  "
        f"{'PM AI':>6} {'Rg AI':>6} {'Nc AI':>6}  "
        f"{'PM bytes':>9} {'Rg bytes':>9}  Attrib"
    )
    print(header)
    print("-" * len(header))
    for cmp in comparisons:
        ncu = cmp.ncu
        print(
            f"{cmp.workload.name:<14} {cmp.hot_line:>4}  "
            f"{cmp.pm.dram_bw_pct:>7.1f} {cmp.rg.dram_bw_pct:>7.1f} "
            f"{(ncu.dram_bw_pct if ncu else 0):>7.1f}  "
            f"{cmp.rg.tc_pct:>6.1f} "
            f"{('YES' if cmp.rg.tc_underutilized and cmp.rg.tc_pct > 0 else '—'):>6}  "
            f"{cmp.pm.ai:>6.0f} {cmp.rg.ai:>6.0f} "
            f"{(ncu.naive_ai if ncu else 0):>6.0f}  "
            f"{cmp.pm.dram_bytes_per_replay / 1e6:>7.1f}M "
            f"{cmp.rg.dram_bytes_per_replay / 1e6:>7.1f}M  "
            f"{'OK' if cmp.attribution_ok else 'CHK'}"
        )
    print()
    print("Legend:")
    print("  PM  = multipass sampling; hybrid AI/bytes when dram__bytes.sum missing.")
    print("  Rg  = --gpu-pm-precise range on hot line; bytes/BW/AI best for GEMM.")
    print("  Nc  = one Nsight kernel replay; not full forward pass.")
    print()
    print("Recommended use:")
    print("  * Trust PM + Range for GPU ms and line attribution on all workloads.")
    print("  * GEMM: validate PM hybrid bytes/AI against Range and Nsight.")
    print("  * Forward: trust GPU ms + range TC%; BW/bytes/AI suppressed on hot line.")
    print("  * TC low = tensor-core % < 15% on a forward line (try FP16/BF16).")
    print("  * Nsight: SOL on one profiled kernel; use PM bound only when non-blank.")


def _artifact_paths(out_dir: Path, spec: WorkloadSpec) -> tuple[Path, Path, Path]:
    mp = out_dir / f"{spec.name}-mp.json"
    rg = out_dir / f"{spec.name}-range.json"
    ncu = out_dir / f"{spec.name}.ncu-rep"
    return mp, rg, ncu


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare PM multipass, range, and Nsight on realistic workloads"
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="directory with *-mp.json artifacts")
    parser.add_argument("--workload", default="", help="single workload name (default: all found)")
    parser.add_argument("--iters", type=int, default=0, help="override iteration count")
    parser.add_argument("--hot-line", type=int, default=0, help="override hot line (0=auto)")
    parser.add_argument("--matrix", action="store_true", help="print cross-workload summary table")
    parser.add_argument("--quick", action="store_true", help="with --matrix, only gemm/resnet50/mobilenet")
    args = parser.parse_args()

    out_dir = args.out_dir
    if not out_dir.is_dir():
        raise SystemExit(f"output directory not found: {out_dir}")

    if args.workload:
        specs = [workload_by_name(args.workload)]
    elif args.matrix:
        specs = list(workloads_for_run(quick=args.quick))
    else:
        specs = list(workloads_for_run(quick=False))

    comparisons: list[WorkloadComparison] = []
    for spec in specs:
        mp_path, range_path, ncu_path = _artifact_paths(out_dir, spec)
        if not mp_path.is_file() or not range_path.is_file():
            if args.workload or not args.matrix:
                raise SystemExit(f"missing profiles for {spec.name} in {out_dir}")
            continue
        iters = args.iters or spec.default_iters
        hot = args.hot_line or None
        ncu = ncu_path if ncu_path.is_file() else None
        cmp = build_comparison(
            spec,
            mp_json=mp_path,
            range_json=range_path,
            ncu_rep=ncu,
            hot_line=hot,
            iters=iters,
        )
        comparisons.append(cmp)
        if not args.matrix or args.workload:
            print_comparison(cmp)
            print()

    if args.matrix and len(comparisons) > 1:
        print_matrix(comparisons)
    elif args.matrix and len(comparisons) == 1:
        print_matrix(comparisons)
    elif not comparisons:
        raise SystemExit(f"no workload profiles found in {out_dir}")


if __name__ == "__main__":
    main()
