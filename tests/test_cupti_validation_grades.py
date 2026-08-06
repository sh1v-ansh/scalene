"""Unit tests for CUPTI reliability grading (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))

from cupti_validation_grades import (
    GRADE_A,
    GRADE_B,
    GRADE_C,
    GRADE_F,
    grade_hot_line,
)


def _line(
    *,
    kernel_ms: float = 1000.0,
    bw: float = 100.0,
    flop: float = 15.0,
    ai: float = 50.0,
    ai_source: str = "estimated_roofline",
    bound: str = "memory",
) -> dict:
    return {
        "n_gpu_kernel_time_sec": kernel_ms / 1000.0,
        "n_gpu_dram_bw_pct": bw,
        "n_gpu_flops_pct": flop,
        "n_gpu_arithmetic_intensity": ai,
        "n_gpu_ai_source": ai_source,
        "gpu_bottleneck": bound,
    }


def test_grade_f_on_validation_issues() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": True, "gpu_pm_mode": "multipass"},
        hot_line=_line(),
        validation_issues=["bound='compute' not in ('memory',)"],
        require_pm=True,
        gpu_pm_mode="multipass",
        expected_bound=("memory",),
        min_kernel_ms=500.0,
    )
    assert g.grade == GRADE_F


def test_grade_b_multipass_estimated_ai() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": True, "gpu_pm_mode": "multipass"},
        hot_line=_line(ai_source="estimated_roofline"),
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="multipass",
        expected_bound=("memory",),
        min_kernel_ms=500.0,
    )
    assert g.grade == GRADE_B
    assert g.trust_gpu_ms is True
    assert g.trust_pm_throughput is True
    assert g.trust_ai is False


def test_grade_a_counter_ai() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": True, "gpu_pm_mode": "multipass"},
        hot_line=_line(ai_source="counters", ai=2.5),
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="multipass",
        expected_bound=("memory",),
        min_kernel_ms=500.0,
    )
    assert g.grade == GRADE_A
    assert g.trust_ai is True


def test_grade_b_single_pass_bw_only() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": True, "gpu_pm_mode": "sampled"},
        hot_line=_line(flop=0.0, ai=0.0, ai_source="", bound="memory"),
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="sampled",
        expected_bound=("memory", "compute", "occupancy"),
        min_kernel_ms=500.0,
    )
    assert g.grade == GRADE_B
    assert g.trust_pm_throughput is True


def test_grade_c_pm_inactive() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": False, "gpu_pm_mode": "sampled"},
        hot_line=_line(bw=0.0, flop=0.0, ai=0.0, ai_source="", bound=""),
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="sampled",
        min_kernel_ms=25.0,
    )
    assert g.grade == GRADE_C


def test_grade_a_range_exact_ai() -> None:
    g = grade_hot_line(
        profile={
            "cupti_gpu": True,
            "cupti_pm_sampling": False,
            "cupti_range_profiling": True,
            "gpu_pm_mode": "range",
        },
        hot_line={
            **_line(ai_source="counters", ai=5.67, flop=0.0),
            "gpu_counter_precision": "exact",
        },
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="range",
        expected_bound=("memory",),
        min_kernel_ms=500.0,
    )
    assert g.grade == GRADE_A
    assert g.trust_ai is True


def test_grade_range_inst_proxy_exact_bytes_grade_b() -> None:
    g = grade_hot_line(
        profile={
            "cupti_gpu": True,
            "cupti_range_profiling": True,
            "gpu_pm_mode": "range",
        },
        hot_line={
            **_line(
                ai_source="inst_instruction_proxy",
                ai=4.7,
                flop=0.0,
                bound="",
            ),
            "gpu_counter_precision": "exact",
        },
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="range",
        expected_bound=("memory", "compute", ""),
        min_kernel_ms=100.0,
    )
    assert g.grade == GRADE_B
    assert g.trust_ai is False
    assert g.trust_pm_throughput is True


def test_grade_range_inst_proxy_trusts_elapsed_bound() -> None:
    g = grade_hot_line(
        profile={
            "cupti_gpu": True,
            "cupti_range_profiling": True,
            "gpu_pm_mode": "range",
        },
        hot_line={
            **_line(
                ai_source="inst_instruction_proxy",
                ai=0.09,
                flop=0.0,
                bound="memory",
            ),
            "gpu_counter_precision": "exact",
        },
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="range",
        expected_bound=("memory", "compute", ""),
        min_kernel_ms=100.0,
    )
    assert g.grade == GRADE_B
    assert g.trust_ai is False
    assert g.trust_bound is True


def test_meets_min_grade() -> None:
    g = grade_hot_line(
        profile={"cupti_gpu": True, "cupti_pm_sampling": True, "gpu_pm_mode": "multipass"},
        hot_line=_line(ai_source="estimated_roofline"),
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="multipass",
        expected_bound=("memory",),
        min_kernel_ms=500.0,
    )
    assert g.meets_min(GRADE_B) is True
    assert g.meets_min(GRADE_A) is False
