"""Unit tests for three-tier comparison helpers (no GPU required)."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

TEST_DIR = Path(__file__).resolve().parent.parent / "test"
sys.path.insert(0, str(TEST_DIR))

from compare_three_tiers import (  # noqa: E402
    TierSnapshot,
    WorkloadComparison,
    _line_in_profile,
    _reliability_rows,
    _tier_from_profile,
    build_comparison,
    print_matrix,
)
from three_tier_workloads import workload_by_name  # noqa: E402


def _sample_line(
    *,
    kernel_sec: float = 1.0,
    bw: float = 13.0,
    sm: float = 50.0,
    ai: float = 330.0,
    ai_src: str = "sass_static",
    bound: str = "compute",
    precision: str = "exact",
    dram_bytes: float = 2.0e9,
    replays: int = 5,
) -> dict:
    return {
        "lineno": 37,
        "n_gpu_kernel_time_sec": kernel_sec,
        "n_gpu_dram_bw_pct": bw,
        "n_gpu_flops_pct": sm,
        "n_gpu_arithmetic_intensity": ai,
        "n_gpu_ai_source": ai_src,
        "gpu_bottleneck": bound,
        "gpu_counter_precision": precision,
        "n_gpu_dram_bytes": dram_bytes,
        "n_gpu_range_replay_count": replays,
    }


def _profile_for_line(line: dict, *, pm_mode: str = "range") -> dict:
    return {
        "cupti_gpu": True,
        "gpu_pm_mode": pm_mode,
        "files": {
            r"C:\proj\test\cupti_bench.py": {
                "lines": [line],
            }
        },
    }


def test_line_in_profile_finds_script() -> None:
    prof = _profile_for_line(_sample_line())
    row = _line_in_profile(prof, 37, "cupti_bench.py")
    assert row["n_gpu_kernel_time_sec"] == pytest.approx(1.0)


def test_tier_from_profile_per_replay_bytes() -> None:
    prof = _profile_for_line(_sample_line(dram_bytes=2.0e9, replays=5))
    prof["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0][
        "n_gpu_dram_bytes_per_replay"
    ] = 400e6
    prof["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0][
        "n_gpu_bytes_replay_count"
    ] = 5
    tier = _tier_from_profile(
        prof,
        script_base="cupti_bench.py",
        hot_line=37,
        iters=200,
        label="Range",
        ncu_dram_bytes=400e6,
    )
    assert tier.dram_bytes_per_replay == pytest.approx(400e6)
    assert tier.kernel_ms_per_iter == pytest.approx(5.0)


def test_build_comparison_gemm(tmp_path: Path) -> None:
    spec = workload_by_name("gemm")
    line = _sample_line()
    mp = _profile_for_line(deepcopy(line), pm_mode="multipass")
    mp["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0]["gpu_counter_precision"] = "sampled"
    mp["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0]["n_gpu_dram_bw_pct"] = 0.0
    mp["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0]["n_gpu_flops_pct"] = 16.7
    mp["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0]["n_gpu_ai_source"] = "estimated_roofline"
    rg = _profile_for_line(deepcopy(line), pm_mode="range")
    rg["files"][r"C:\proj\test\cupti_bench.py"]["lines"][0]["gpu_counter_precision"] = "exact"

    mp_path = tmp_path / "gemm-mp.json"
    rg_path = tmp_path / "gemm-range.json"
    mp_path.write_text(json.dumps(mp), encoding="utf-8")
    rg_path.write_text(json.dumps(rg), encoding="utf-8")

    cmp = build_comparison(
        spec,
        mp_json=mp_path,
        range_json=rg_path,
        ncu_rep=None,
        hot_line=37,
        iters=200,
    )
    assert cmp.pm.pm_mode == "multipass"
    assert cmp.rg.precision == "exact"
    assert cmp.rg.dram_bw_pct == pytest.approx(13.0)
    assert cmp.attribution_ok is True


def test_reliability_rows_gemm() -> None:
    spec = workload_by_name("gemm")
    cmp = WorkloadComparison(
        workload=spec,
        hot_line=37,
        iters=200,
        attribution_ok=True,
        top_line=37,
        pm=TierSnapshot(
            label="PM",
            pm_mode="multipass",
            precision="sampled",
            kernel_ms_per_iter=600.0,
            dram_bw_pct=0.0,
            sm_pct=16.7,
            tc_pct=0.0,
            ai=5.0,
            ai_src="estimated_roofline",
            bound="",
            dram_bytes_cumulative=0.0,
            dram_bytes_per_replay=0.0,
            range_replays=0,
            sm_note="occ proxy",
        ),
        rg=TierSnapshot(
            label="Range",
            pm_mode="range",
            precision="exact",
            kernel_ms_per_iter=600.0,
            dram_bw_pct=13.3,
            sm_pct=50.0,
            tc_pct=0.0,
            ai=334.0,
            ai_src="sass_static",
            bound="compute",
            dram_bytes_cumulative=2e9,
            dram_bytes_per_replay=400e6,
            range_replays=5,
            sm_note="gemm_static est.",
        ),
        ncu=None,
    )
    rows = {r[0]: (r[1], r[2], r[3]) for r in _reliability_rows(cmp)}
    assert rows["GPU ms / iter"] == ("high", "high", "high")
    assert rows["DRAM BW%"][0] == "low"
    assert rows["DRAM BW%"][1] == "high"
    assert rows["Arithmetic intensity"][1] == "high"


def test_workload_registry_quick() -> None:
    from three_tier_workloads import workloads_for_run

    quick = workloads_for_run(quick=True)
    assert [w.name for w in quick] == ["gemm", "resnet50", "mobilenet"]


def test_print_matrix_smoke(capsys) -> None:
    spec = workload_by_name("gemm")
    cmp = WorkloadComparison(
        workload=spec,
        hot_line=37,
        iters=200,
        attribution_ok=True,
        top_line=37,
        pm=TierSnapshot("PM", "multipass", "sampled", 6.0, 0, 16.7, 0, 0, "", "", 0, 0, 0),
        rg=TierSnapshot("Rg", "range", "exact", 6.0, 13.3, 50, 0, 334, "sass_static", "compute", 2e9, 400e6, 5),
        ncu=None,
    )
    print_matrix([cmp])
    out = capsys.readouterr().out
    assert "gemm" in out
    assert "Three-tier matrix" in out
