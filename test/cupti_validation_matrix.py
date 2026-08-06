"""Run or validate CUPTI profiles against workload-specific expectations.

Checks directional correctness (bound labels, PM column presence, AI source) for
sampled/multipass tiers, and range-mode BW% + AI presence for ``--gpu-pm-precise``
(grade A when sass counters validate; grade B with inst_executed proxy on Ada).

Usage (admin PowerShell on Windows for PM columns):

    python test/cupti_validation_matrix.py --validate-only /path/to/profile-dir
    python test/cupti_validation_matrix.py --run --out-dir %TEMP%\\cupti-matrix
    python test/cupti_validation_matrix.py --run --quick   # smoke + mem_bound only

Each workload defines soft expectations (min/max ranges) and an **A/B/C/F reliability
grade** (see ``cupti_validation_grades.py``). Use ``--strict`` to fail on
validation errors (grade F); use ``--min-grade B`` to fail when results are not
reliable enough for optimization hints.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parent.parent
WORKLOADS_DIR = Path(__file__).resolve().parent / "cupti_workloads"
_TEST_DIR = Path(__file__).resolve().parent
if str(_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TEST_DIR))

from cupti_validation_grades import (  # noqa: E402
    GRADE_A,
    GRADE_B,
    GRADE_C,
    GRADE_F,
    ReliabilityGrade,
    format_grade_report,
    grade_hot_line,
)


@dataclass
class LineExpect:
    """Soft checks on one source line in a profile."""

    min_kernel_ms: float = 0.0
    bound_in: Optional[tuple[str, ...]] = None
    min_bw_pct: Optional[float] = None
    max_bw_pct: Optional[float] = None
    min_flop_pct: Optional[float] = None
    ai_source_in: Optional[tuple[str, ...]] = None
    min_ai: Optional[float] = None
    require_pm: bool = False
    precision_in: Optional[tuple[str, ...]] = None


@dataclass
class WorkloadCase:
    name: str
    script: Path
    scalene_args: list[str]
    hot_line: int
    sync_line: Optional[int] = None
    hot: LineExpect = field(default_factory=LineExpect)
    sync: Optional[LineExpect] = None
    require_cupti_gpu: bool = True
    require_pm: bool = False
    require_range: bool = False
    gpu_pm_mode: Optional[str] = None
    timeout_sec: float = 300.0


def _line_by_lineno(profile: dict[str, Any], lineno: int) -> dict[str, Any]:
    for fdata in profile.get("files", {}).values():
        for line in fdata.get("lines", []):
            if int(line.get("lineno", -1)) == lineno:
                return line
    return {}


def _check_line(label: str, line: dict[str, Any], exp: LineExpect) -> list[str]:
    issues: list[str] = []
    kt = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
    ms = kt * 1000.0
    if ms < exp.min_kernel_ms:
        issues.append(f"{label}: kernel {ms:.1f}ms < min {exp.min_kernel_ms}ms")

    bound = str(line.get("gpu_bottleneck", "") or "")
    if exp.bound_in is not None and bound and bound not in exp.bound_in:
        issues.append(f"{label}: bound={bound!r} not in {exp.bound_in}")

    bw = float(line.get("n_gpu_dram_bw_pct", 0) or 0)
    if exp.min_bw_pct is not None and bw < exp.min_bw_pct:
        issues.append(f"{label}: BW%={bw} < min {exp.min_bw_pct}")
    if exp.max_bw_pct is not None and bw > exp.max_bw_pct:
        issues.append(f"{label}: BW%={bw} > max {exp.max_bw_pct}")

    flop = float(line.get("n_gpu_flops_pct", 0) or 0)
    if exp.min_flop_pct is not None and flop < exp.min_flop_pct:
        issues.append(f"{label}: FLOP%={flop} < min {exp.min_flop_pct}")

    ai_src = str(line.get("n_gpu_ai_source", "") or "")
    if exp.ai_source_in is not None and ai_src and ai_src not in exp.ai_source_in:
        issues.append(f"{label}: ai_source={ai_src!r} not in {exp.ai_source_in}")

    if exp.require_pm and bw <= 0 and flop <= 0:
        issues.append(f"{label}: PM required but BW% and FLOP% both missing")

    ai = float(line.get("n_gpu_arithmetic_intensity", 0) or 0)
    if exp.min_ai is not None and ai < exp.min_ai:
        issues.append(f"{label}: AI={ai} < min {exp.min_ai}")
    if exp.min_ai is not None and exp.ai_source_in and not ai_src:
        issues.append(
            f"{label}: n_gpu_ai_source missing (check peak_fp32_flops_per_sec / dram bytes)"
        )

    prec = str(line.get("gpu_counter_precision", "") or "")
    if exp.precision_in is not None and prec and prec not in exp.precision_in:
        issues.append(f"{label}: gpu_counter_precision={prec!r} not in {exp.precision_in}")

    return issues


def validate_profile(case: WorkloadCase, profile: dict[str, Any]) -> list[str]:
    issues: list[str] = []

    if case.require_cupti_gpu and not profile.get("cupti_gpu"):
        issues.append("cupti_gpu is false")
        return issues

    if case.require_range and not profile.get("cupti_range_profiling"):
        issues.append("cupti_range_profiling is false (need admin on Windows)")

    if case.require_pm and not case.require_range and not profile.get("cupti_pm_sampling"):
        issues.append("cupti_pm_sampling is false (need admin on Windows)")

    if case.gpu_pm_mode is not None:
        mode = profile.get("gpu_pm_mode", "")
        if mode != case.gpu_pm_mode:
            issues.append(f"gpu_pm_mode={mode!r} expected {case.gpu_pm_mode!r}")

    hot_line = _line_by_lineno(profile, case.hot_line)
    if not hot_line:
        issues.append(f"hot line {case.hot_line} not found in profile")
    else:
        issues.extend(_check_line(f"line {case.hot_line}", hot_line, case.hot))

    if case.sync_line is not None and case.sync is not None:
        sync_line = _line_by_lineno(profile, case.sync_line)
        if sync_line:
            issues.extend(_check_line(f"line {case.sync_line}", sync_line, case.sync))

    return issues


def _range_case(bench: Path) -> WorkloadCase:
    bench_precise = "test/cupti_bench.py:37"
    return WorkloadCase(
        name="mem-bound-gemm-range",
        script=bench,
        scalene_args=[
            "--gpu",
            f"--gpu-pm-precise={bench_precise}",
            "--no-browser",
        ],
        hot_line=37,
        sync_line=38,
        require_range=True,
        gpu_pm_mode="range",
        timeout_sec=120.0,
        hot=LineExpect(
            min_kernel_ms=500.0,
            bound_in=("memory",),
            min_bw_pct=50.0,
            min_ai=0.01,
            # Ada range often yields inst_executed proxy (not sass FLOP/byte exact).
            ai_source_in=("counters", "inst_instruction_proxy"),
            precision_in=("exact", "sampled"),
        ),
        sync=LineExpect(bound_in=("sync", "memory", "compute", "occupancy", "launch", "")),
    )


def workload_cases(
    *, quick: bool = False, include_range: bool = False, range_only: bool = False
) -> list[WorkloadCase]:
    bench = REPO / "test" / "cupti_bench.py"
    smoke = REPO / "test" / "cupti_smoke.py"

    if range_only:
        return [_range_case(bench)]

    cases: list[WorkloadCase] = [
        WorkloadCase(
            name="smoke-default",
            script=smoke,
            scalene_args=["--gpu", "--no-browser"],
            hot_line=29,
            sync_line=30,
            hot=LineExpect(min_kernel_ms=25.0),
            sync=LineExpect(bound_in=("sync",)),
        ),
        WorkloadCase(
            name="mem-bound-gemm-multipass",
            script=bench,
            scalene_args=["--gpu", "--gpu-pm-multipass", "--no-browser"],
            hot_line=37,
            sync_line=38,
            require_pm=True,
            gpu_pm_mode="multipass",
            timeout_sec=240.0,
            hot=LineExpect(
                min_kernel_ms=500.0,
                bound_in=("memory", "compute", ""),
                min_bw_pct=50.0,
                # Ada often skips dram__bytes pass; occupancy-as-FLOP% + BW% is grade B.
                min_flop_pct=10.0,
                require_pm=True,
            ),
            sync=LineExpect(bound_in=("sync", "memory", "compute", "occupancy", "launch", "")),
        ),
        WorkloadCase(
            name="mem-bound-gemm-single-pass",
            script=bench,
            scalene_args=["--gpu", "--no-browser"],
            hot_line=37,
            require_pm=True,
            gpu_pm_mode="sampled",
            hot=LineExpect(
                min_kernel_ms=500.0,
                min_bw_pct=50.0,
                require_pm=True,
            ),
        ),
        WorkloadCase(
            name="compute-bound-multipass",
            script=WORKLOADS_DIR / "compute_bound.py",
            scalene_args=["--gpu", "--gpu-pm-multipass", "--no-browser"],
            hot_line=25,
            require_pm=True,
            gpu_pm_mode="multipass",
            hot=LineExpect(
                min_kernel_ms=200.0,
                bound_in=("compute", "occupancy", "memory", ""),
                # Ada BW% often pegs at 100 even when FLOP% dominates; use FLOP% instead.
                min_flop_pct=40.0,
                ai_source_in=("estimated_roofline", "counters"),
            ),
        ),
        WorkloadCase(
            name="launch-overhead",
            script=WORKLOADS_DIR / "launch_overhead.py",
            scalene_args=["--gpu", "--no-browser"],
            hot_line=26,
            timeout_sec=420.0,
            hot=LineExpect(
                min_kernel_ms=0.0,
                bound_in=("launch", "sync", "memory", "compute", "occupancy", ""),
            ),
        ),
        WorkloadCase(
            name="sync-heavy",
            script=WORKLOADS_DIR / "sync_heavy.py",
            scalene_args=["--gpu", "--no-browser"],
            hot_line=24,
            sync_line=26,
            timeout_sec=180.0,
            hot=LineExpect(min_kernel_ms=25.0),
            sync=LineExpect(bound_in=("sync",)),
        ),
    ]

    if include_range:
        cases.append(_range_case(bench))

    if quick:
        return [cases[0], cases[1]]
    return cases


def run_case(
    case: WorkloadCase,
    out_json: Path,
    python: str,
    *,
    case_index: int,
    case_total: int,
) -> int:
    cmd = [python, "-u", "-m", "scalene", "run", *case.scalene_args, "-o", str(out_json), str(case.script)]
    print(
        f"  RUN [{case_index}/{case_total}] "
        f"(timeout {case.timeout_sec:.0f}s): {' '.join(cmd)}"
    )
    print("  ... profiling (Scalene output below) ...", flush=True)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            check=False,
            timeout=case.timeout_sec,
        )
    except subprocess.TimeoutExpired:
        print(
            f"  FAIL: timed out after {case.timeout_sec:.0f}s "
            f"(set CUPTI_LAUNCH_ITERS lower for launch-overhead, or use --quick)"
        )
        return 124
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="CUPTI workload validation matrix")
    parser.add_argument("--run", action="store_true", help="profile each workload")
    parser.add_argument(
        "--validate-only",
        metavar="DIR",
        help="validate existing JSON profiles named <case>.json in DIR",
    )
    parser.add_argument("--out-dir", type=Path, help="output directory for --run")
    parser.add_argument("--quick", action="store_true", help="smoke + mem_bound multipass only")
    parser.add_argument(
        "--range",
        action="store_true",
        help="append mem-bound-gemm-range to the full matrix",
    )
    parser.add_argument(
        "--range-only",
        action="store_true",
        help="run/validate only the range (--gpu-pm-precise) workload",
    )
    parser.add_argument("--strict", action="store_true", help="exit 1 on validation failure (grade F)")
    parser.add_argument(
        "--min-grade",
        choices=(GRADE_A, GRADE_B, GRADE_C, GRADE_F),
        default=GRADE_B,
        help="exit 1 when any case grades below this (default: B)",
    )
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    cases = workload_cases(
        quick=args.quick,
        include_range=args.range,
        range_only=args.range_only,
    )
    failed = 0
    grade_failed = 0
    skipped_pm = 0
    grades: list[tuple[str, str]] = []

    print(f"Validation matrix: {len(cases)} workload(s)")
    if args.run and not args.quick:
        print(
            "  Full matrix: expect ~10–20 min (multipass ×5 passes). "
            "Use --quick for smoke + mem-bound only (~3–5 min).\n"
        )
    else:
        print()

    for idx, case in enumerate(cases, start=1):
        print(f"=== {case.name} ===")
        if args.run:
            if args.out_dir is None:
                raise SystemExit("--out-dir required with --run")
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out_json = args.out_dir / f"{case.name}.json"
            rc = run_case(
                case,
                out_json,
                args.python,
                case_index=idx,
                case_total=len(cases),
            )
            if rc != 0:
                print(f"  FAIL: scalene exited {rc}")
                failed += 1
                continue
            profile_path = out_json
        elif args.validate_only:
            profile_path = Path(args.validate_only) / f"{case.name}.json"
            if not profile_path.is_file():
                print(f"  SKIP: missing {profile_path}")
                continue
        else:
            print("  SKIP: pass --run or --validate-only")
            continue

        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        issues = validate_profile(case, profile)
        hot = _line_by_lineno(profile, case.hot_line)
        reliability = grade_hot_line(
            profile=profile,
            hot_line=hot,
            validation_issues=issues,
            require_pm=case.require_pm or case.require_range,
            gpu_pm_mode=case.gpu_pm_mode,
            expected_bound=case.hot.bound_in,
            min_kernel_ms=case.hot.min_kernel_ms,
        )
        grades.append((case.name, reliability.grade))

        pm_inactive = case.require_range and not profile.get("cupti_range_profiling")
        pm_inactive = pm_inactive or (
            case.require_pm and not case.require_range and not profile.get("cupti_pm_sampling")
        )
        if pm_inactive:
            skipped_pm += 1
            print("  NOTE: PM inactive — re-run in Administrator PowerShell for PM checks")

        print(format_grade_report(reliability))

        if issues:
            print("  CHECKS FAILED:")
            for issue in issues:
                print(f"    - {issue}")
            failed += 1
        elif hot:
            print(
                f"  hot line {case.hot_line}: "
                f"ms={float(hot.get('n_gpu_kernel_time_sec', 0) or 0)*1000:.0f} "
                f"BW%={hot.get('n_gpu_dram_bw_pct')} "
                f"FLOP%={hot.get('n_gpu_flops_pct')} "
                f"AI={hot.get('n_gpu_arithmetic_intensity')} "
                f"({hot.get('n_gpu_ai_source', '')}) "
                f"bound={hot.get('gpu_bottleneck')!r}"
            )

        if args.strict and issues:
            pass  # counted in failed
        elif not reliability.meets_min(args.min_grade):
            print(
                f"  BELOW MIN GRADE {args.min_grade} "
                f"(got {reliability.grade})"
            )
            grade_failed += 1
        print()

    print("=== Reliability summary ===")
    for name, g in grades:
        print(f"  {name}: {g}")
    print()
    print(
        f"Summary: {failed} validation failed, {grade_failed} below min grade "
        f"{args.min_grade}, {skipped_pm} PM-skipped (of {len(cases)} cases)"
    )
    if args.strict and failed:
        raise SystemExit(1)
    if grade_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
