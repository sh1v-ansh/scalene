"""Unit tests for Phase 3 range profile summarizer (no GPU required)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TEST_DIR = Path(__file__).resolve().parent.parent / "test"
sys.path.insert(0, str(TEST_DIR))

from summarize_phase3_range_torchbench import (  # noqa: E402
    CASES,
    _exact_precision_leaks,
    _summarize_range,
)


def _write_profile(path: Path, profile: dict) -> None:
    path.write_text(json.dumps(profile), encoding="utf-8")


def _base_profile(
    *,
    script_path: str,
    hot_line: int,
    hot_fields: dict,
    other_lines: list[tuple[int, dict]] | None = None,
) -> dict:
    lines = [{"lineno": hot_line, **hot_fields}]
    for lineno, fields in other_lines or []:
        lines.append({"lineno": lineno, **fields})
    return {
        "cupti_gpu": True,
        "cupti_range_profiling": True,
        "gpu_pm_mode": "range",
        "files": {
            script_path: {
                "lines": lines,
                "functions": [],
            }
        },
    }


def test_summarize_range_passes_gemm_like(tmp_path: Path) -> None:
    case = next(c for c in CASES if c["name"] == "gemm")
    prof = _base_profile(
        script_path="C:/proj/test/cupti_bench.py",
        hot_line=37,
        hot_fields={
            "n_gpu_kernel_time_sec": 1.2,
            "n_gpu_dram_bw_pct": 95.0,
            "n_gpu_flops_pct": 0.0,
            "n_gpu_arithmetic_intensity": 5.5,
            "n_gpu_ai_source": "counters",
            "gpu_counter_precision": "exact",
            "gpu_bottleneck": "memory",
        },
        other_lines=[(38, {"n_gpu_kernel_time_sec": 0.01, "gpu_counter_precision": ""})],
    )
    range_path = tmp_path / case["json_range"]
    _write_profile(range_path, prof)
    status, messages = _summarize_range(range_path, case=case, mp_path=None)
    assert status == "PASS"
    assert any("grade=A" in m or "grade=B" in m for m in messages)


def test_summarize_range_fails_attribution(tmp_path: Path) -> None:
    case = next(c for c in CASES if c["name"] == "resnet50")
    prof = _base_profile(
        script_path="C:/proj/test/cupti_torchbench/resnet50_infer.py",
        hot_line=33,
        hot_fields={
            "n_gpu_kernel_time_sec": 0.05,
            "n_gpu_dram_bw_pct": 90.0,
            "n_gpu_arithmetic_intensity": 0.1,
            "n_gpu_ai_source": "inst_instruction_proxy",
            "gpu_counter_precision": "exact",
            "gpu_bottleneck": "",
        },
        other_lines=[(28, {"n_gpu_kernel_time_sec": 2.0, "gpu_counter_precision": ""})],
    )
    range_path = tmp_path / case["json_range"]
    _write_profile(range_path, prof)
    status, messages = _summarize_range(range_path, case=case, mp_path=None)
    assert status == "PARTIAL"
    assert any("attribution" in m for m in messages)


def test_exact_precision_leak_detected() -> None:
    profile = {
        "files": {
            "f.py": {
                "lines": [
                    {"lineno": 10, "n_gpu_kernel_time_sec": 1.0, "gpu_counter_precision": "exact"},
                    {"lineno": 20, "n_gpu_kernel_time_sec": 0.5, "gpu_counter_precision": "exact"},
                ]
            }
        }
    }
    leaks = _exact_precision_leaks(profile, "f.py", {10})
    assert leaks == ["line 20 has gpu_counter_precision=exact (leak)"]
