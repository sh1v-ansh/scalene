"""Reliability grading for CUPTI profile validation (A/B/C/F).

Grades measure how much to trust each workload's hot-line columns for
optimization guidance — not whether Scalene ran successfully.

  A — Trust GPU ms + PM throughput + bound for hints
  B — Directional only (occupancy-as-FLOP%, roofline AI, single-pass BW% only)
  C — Incomplete PM (missing columns, inactive PM, short run)
  F — Broken (validation failed, no attribution, wrong labels)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

GRADE_A = "A"
GRADE_B = "B"
GRADE_C = "C"
GRADE_F = "F"

GRADE_ORDER = {GRADE_F: 0, GRADE_C: 1, GRADE_B: 2, GRADE_A: 3}

GRADE_SUMMARY = {
    GRADE_A: "trust for optimization hints (exact AI when counters validate)",
    GRADE_B: "directional only (occupancy FLOP% proxy and/or roofline AI)",
    GRADE_C: "incomplete PM (re-run longer, admin, or use multipass)",
    GRADE_F: "broken (attribution, validation, or bound mismatch)",
}


@dataclass
class ReliabilityGrade:
    """Per-workload reliability assessment for the hot line."""

    grade: str
    reasons: list[str] = field(default_factory=list)
    trust_gpu_ms: bool = False
    trust_pm_throughput: bool = False
    trust_bound: bool = False
    trust_ai: bool = False

    def meets_min(self, min_grade: str) -> bool:
        return GRADE_ORDER.get(self.grade, 0) >= GRADE_ORDER.get(min_grade, 0)


def _hot_line_fields(line: Mapping[str, Any]) -> dict[str, Any]:
    kt = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
    return {
        "kernel_ms": kt * 1000.0,
        "bw_pct": float(line.get("n_gpu_dram_bw_pct", 0) or 0),
        "flop_pct": float(line.get("n_gpu_flops_pct", 0) or 0),
        "ai": float(line.get("n_gpu_arithmetic_intensity", 0) or 0),
        "ai_source": str(line.get("n_gpu_ai_source", "") or ""),
        "bound": str(line.get("gpu_bottleneck", "") or ""),
    }


def grade_hot_line(
    *,
    profile: Mapping[str, Any],
    hot_line: Mapping[str, Any],
    validation_issues: list[str],
    require_pm: bool,
    gpu_pm_mode: Optional[str],
    expected_bound: Optional[tuple[str, ...]] = None,
    min_kernel_ms: float = 0.0,
) -> ReliabilityGrade:
    """Assign A/B/C/F for one profile hot line."""
    if validation_issues:
        return ReliabilityGrade(
            grade=GRADE_F,
            reasons=list(validation_issues),
        )

    if not profile.get("cupti_gpu"):
        return ReliabilityGrade(
            grade=GRADE_F,
            reasons=["cupti_gpu is false"],
        )

    if not hot_line:
        return ReliabilityGrade(
            grade=GRADE_F,
            reasons=["hot line missing from profile"],
        )

    f = _hot_line_fields(hot_line)
    reasons: list[str] = []
    trust_gpu_ms = f["kernel_ms"] >= min_kernel_ms
    if not trust_gpu_ms:
        reasons.append(
            f"GPU ms {f['kernel_ms']:.1f} below minimum {min_kernel_ms:.1f}"
        )

    pm_active = bool(profile.get("cupti_pm_sampling")) or bool(
        profile.get("cupti_range_profiling")
    )
    has_bw = f["bw_pct"] > 0.0
    has_flop = f["flop_pct"] > 0.0
    ai_source = f["ai_source"]
    mode = gpu_pm_mode or profile.get("gpu_pm_mode") or ""
    precision = str(hot_line.get("gpu_counter_precision", "") or "")

    if require_pm and not pm_active:
        return ReliabilityGrade(
            grade=GRADE_C,
            reasons=["PM inactive (admin / perf counters required on Windows)"],
            trust_gpu_ms=trust_gpu_ms,
        )

    if mode == "range":
        if not profile.get("cupti_range_profiling"):
            return ReliabilityGrade(
                grade=GRADE_C,
                reasons=["range profiling inactive (admin / perf counters required)"],
                trust_gpu_ms=trust_gpu_ms,
            )
        trust_pm = has_bw
        if require_pm and not has_bw:
            return ReliabilityGrade(
                grade=GRADE_C,
                reasons=["range mode: missing BW% on targeted line"],
                trust_gpu_ms=trust_gpu_ms,
            )
        if precision != "exact":
            reasons.append(f"gpu_counter_precision={precision!r} (expected exact)")
        bound = f["bound"]
        bound_ok = True
        if expected_bound is not None and bound and bound not in expected_bound:
            bound_ok = False
        trust_bound = bound_ok and bool(bound or not require_pm)
        if ai_source == "counters" and f["ai"] > 0.0:
            trust_ai = True
        elif ai_source == "inst_instruction_proxy" and f["ai"] > 0.0:
            trust_ai = False
            reasons.append("AI is inst_executed proxy, not sass FLOP counters")
            if bound in ("memory", "compute"):
                trust_bound = bound_ok
                reasons.append("bound from elapsed SM:DRAM pair (expert tier)")
        elif f["ai"] > 0.0:
            trust_ai = False
            reasons.append("range AI present but not from hardware counters")
        else:
            trust_ai = False
            if require_pm:
                reasons.append("range mode: AI missing (bytes/ops passes)")
        if bound in ("memory", "compute") and ai_source == "inst_instruction_proxy":
            trust_bound = bound_ok
        if not trust_gpu_ms:
            return ReliabilityGrade(
                grade=GRADE_C,
                reasons=reasons,
                trust_gpu_ms=False,
                trust_pm_throughput=trust_pm,
                trust_bound=trust_bound,
                trust_ai=trust_ai,
            )
        if trust_ai and trust_pm and trust_bound and precision == "exact":
            return ReliabilityGrade(
                grade=GRADE_A,
                reasons=reasons or ["exact range counters validate AI and BW%"],
                trust_gpu_ms=True,
                trust_pm_throughput=True,
                trust_bound=trust_bound,
                trust_ai=True,
            )
        if (
            trust_pm
            and precision == "exact"
            and f["ai"] > 0.0
            and trust_gpu_ms
        ):
            if ai_source == "inst_instruction_proxy":
                reasons.append(
                    "range grade B: exact bytes+inst on target line; "
                    "AI is inst/byte proxy (not sass FLOP/byte); "
                    "bound needs WAIT_FOR_BOUND or sass counters"
                )
            elif not reasons:
                reasons.append("range exact bytes+ops on target line (expert tier)")
            return ReliabilityGrade(
                grade=GRADE_B,
                reasons=reasons,
                trust_gpu_ms=True,
                trust_pm_throughput=True,
                trust_bound=trust_bound,
                trust_ai=trust_ai,
            )
        if trust_pm and trust_bound:
            if not reasons:
                reasons.append("range partial (BW/bound OK; AI or exact tag incomplete)")
            return ReliabilityGrade(
                grade=GRADE_B,
                reasons=reasons,
                trust_gpu_ms=True,
                trust_pm_throughput=True,
                trust_bound=trust_bound,
                trust_ai=trust_ai,
            )
        return ReliabilityGrade(
            grade=GRADE_C,
            reasons=reasons or ["range mode incomplete"],
            trust_gpu_ms=trust_gpu_ms,
            trust_pm_throughput=trust_pm,
            trust_bound=trust_bound,
            trust_ai=trust_ai,
        )

    trust_pm = has_bw or has_flop
    if require_pm and mode == "multipass" and (not has_bw or not has_flop):
        missing = []
        if not has_bw:
            missing.append("BW%")
        if not has_flop:
            missing.append("FLOP%")
        return ReliabilityGrade(
            grade=GRADE_C,
            reasons=[f"multipass incomplete: missing {', '.join(missing)}"],
            trust_gpu_ms=trust_gpu_ms,
            trust_pm_throughput=trust_pm,
        )

    if require_pm and mode == "sampled" and not trust_pm:
        return ReliabilityGrade(
            grade=GRADE_C,
            reasons=["single-pass PM produced no throughput columns"],
            trust_gpu_ms=trust_gpu_ms,
        )

    bound = f["bound"]
    bound_ok = True
    if expected_bound is not None and bound and bound not in expected_bound:
        bound_ok = False
    trust_bound = bound_ok and bool(bound or not require_pm)

    if ai_source == "counters" and f["ai"] > 0.0:
        trust_ai = True
    elif ai_source == "inst_instruction_proxy" and f["ai"] > 0.0:
        trust_ai = False
        reasons.append("AI is inst_executed proxy, not sass FLOP counters")
    elif ai_source == "estimated_roofline" and f["ai"] > 0.0:
        trust_ai = False
        reasons.append("AI is roofline-estimated, not exact op/byte ratio")
        if mode == "multipass" and not bound:
            reasons.append(
                "bound blank on multipass (no SM elapsed:DRAM elapsed SOL pair on Ada)"
            )
            trust_bound = False
    elif f["ai"] > 0.0 and not ai_source:
        trust_ai = False
        reasons.append("AI present but source tag missing")
    else:
        trust_ai = False
        if require_pm and mode == "multipass":
            reasons.append("AI missing on multipass run")

    if not trust_gpu_ms:
        return ReliabilityGrade(
            grade=GRADE_C,
            reasons=reasons,
            trust_gpu_ms=False,
            trust_pm_throughput=trust_pm,
            trust_bound=trust_bound,
            trust_ai=trust_ai,
        )

    # Grade A: counter-validated AI, or multipass with full PM + matching bound.
    if ai_source == "counters" and trust_pm and trust_bound:
        return ReliabilityGrade(
            grade=GRADE_A,
            reasons=reasons or ["exact op counters validate AI"],
            trust_gpu_ms=True,
            trust_pm_throughput=True,
            trust_bound=trust_bound,
            trust_ai=True,
        )

    if (
        mode == "multipass"
        and has_bw
        and has_flop
        and trust_bound
        and (ai_source == "estimated_roofline" or (f["ai"] <= 0.0 and not ai_source))
    ):
        if not reasons:
            reasons.append("FLOP% may be occupancy proxy on Ada; AI needs bytes pass")
        return ReliabilityGrade(
            grade=GRADE_B,
            reasons=reasons,
            trust_gpu_ms=True,
            trust_pm_throughput=True,
            trust_bound=trust_bound,
            trust_ai=False,
        )

    if mode == "sampled" and has_bw and trust_bound and not has_flop:
        if not reasons:
            reasons.append("single-pass Ada: BW% only (expected)")
        return ReliabilityGrade(
            grade=GRADE_B,
            reasons=reasons,
            trust_gpu_ms=True,
            trust_pm_throughput=True,
            trust_bound=trust_bound,
            trust_ai=False,
        )

    if not require_pm and trust_gpu_ms and trust_bound:
        return ReliabilityGrade(
            grade=GRADE_A,
            reasons=reasons or ["Activity-only: kernel ms and bound reliable"],
            trust_gpu_ms=True,
            trust_pm_throughput=False,
            trust_bound=trust_bound,
            trust_ai=False,
        )

    if trust_gpu_ms and (trust_pm or not require_pm):
        if not reasons:
            reasons.append("partial PM or approximate labels")
        return ReliabilityGrade(
            grade=GRADE_B,
            reasons=reasons,
            trust_gpu_ms=True,
            trust_pm_throughput=trust_pm,
            trust_bound=trust_bound,
            trust_ai=trust_ai,
        )

    return ReliabilityGrade(
        grade=GRADE_C,
        reasons=reasons or ["insufficient PM data"],
        trust_gpu_ms=trust_gpu_ms,
        trust_pm_throughput=trust_pm,
        trust_bound=trust_bound,
        trust_ai=trust_ai,
    )


def format_grade_report(grade: ReliabilityGrade) -> str:
    """One-line grade plus trust flags for CLI output."""
    flags = (
        f"gpu_ms={'yes' if grade.trust_gpu_ms else 'no'}"
        f" pm={'yes' if grade.trust_pm_throughput else 'no'}"
        f" bound={'yes' if grade.trust_bound else 'no'}"
        f" ai={'yes' if grade.trust_ai else 'no'}"
    )
    summary = GRADE_SUMMARY.get(grade.grade, "")
    lines = [f"  GRADE {grade.grade}: {summary}", f"    trust: {flags}"]
    for reason in grade.reasons:
        lines.append(f"    - {reason}")
    return "\n".join(lines)
