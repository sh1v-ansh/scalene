"""JSON output includes CUPTI PM metadata fields."""

from __future__ import annotations

from pathlib import Path

import pytest

from scalene.scalene_gpu_bottleneck import (
    GPU_PM_MODE_MULTIPASS,
    GPU_PM_MODE_RANGE,
    GPU_PM_MODE_SAMPLED,
    GPU_COUNTER_PRECISION_EXACT,
    GPU_COUNTER_PRECISION_SAMPLED,
)
from scalene.scalene_json import ScaleneJSON
from scalene.scalene_statistics import (
    Filename,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FFMA_OPS,
    LineNumber,
    ScaleneStatistics,
    gpu_stat_filename,
)


def test_json_profile_includes_gpu_pm_mode(tmp_path: Path) -> None:
    train = tmp_path / "train.py"
    train.write_text("# line 1\n# line 2\nx = 1\n", encoding="utf-8")

    stats = ScaleneStatistics()
    stats.elapsed_time = 2.0
    stats.cpu_stats.total_cpu_samples = 1.0
    fname = Filename(str(train))
    gpu_fname = gpu_stat_filename(train)
    stats.cpu_stats.cpu_samples[fname] = 1.0
    stats.cpu_stats.cpu_samples_c[fname][LineNumber(3)] = 1.0
    stats.gpu_stats.gpu_kernel_time[gpu_fname][LineNumber(3)] = 0.5

    json_out = ScaleneJSON()
    json_out.gpu_pm_enabled = True
    json_out.gpu_pm_mode = GPU_PM_MODE_SAMPLED
    profile = json_out.output_profiles(
        program=fname,
        stats=stats,
        pid=0,
        profile_this_code=lambda _f, _l: True,
        python_alias_dir=tmp_path,
        program_path=fname,
        entrypoint_dir=str(tmp_path),
        program_args=None,
        profile_memory=False,
    )
    assert profile.get("cupti_gpu") is True
    assert profile.get("gpu_pm_mode") == GPU_PM_MODE_SAMPLED

    lines = profile["files"][str(train)]["lines"]
    cupti_line = next(l for l in lines if l.get("n_gpu_kernel_time_sec", 0) > 0)
    assert cupti_line.get("gpu_counter_precision") == "sampled"
    assert cupti_line.get("n_gpu_kernel_time_sec") == 0.5


def test_json_profile_multipass_mode(tmp_path: Path) -> None:
    train = tmp_path / "train.py"
    train.write_text("x = 1\n", encoding="utf-8")

    stats = ScaleneStatistics()
    stats.elapsed_time = 2.0
    stats.cpu_stats.total_cpu_samples = 1.0
    fname = Filename(str(train))
    gpu_fname = gpu_stat_filename(train)
    stats.cpu_stats.cpu_samples[fname] = 1.0
    stats.cpu_stats.cpu_samples_c[fname][LineNumber(1)] = 1.0
    stats.gpu_stats.gpu_kernel_time[gpu_fname][LineNumber(1)] = 0.25

    json_out = ScaleneJSON()
    json_out.gpu_pm_enabled = True
    json_out.gpu_pm_multipass = True
    json_out.gpu_pm_mode = GPU_PM_MODE_MULTIPASS
    profile = json_out.output_profiles(
        program=fname,
        stats=stats,
        pid=0,
        profile_this_code=lambda _f, _l: True,
        python_alias_dir=tmp_path,
        program_path=fname,
        entrypoint_dir=str(tmp_path),
        program_args=None,
        profile_memory=False,
    )
    assert profile.get("gpu_pm_mode") == GPU_PM_MODE_MULTIPASS


def test_json_profile_range_mode_flags(tmp_path: Path) -> None:
    train = tmp_path / "train.py"
    train.write_text("x = 1\n", encoding="utf-8")

    stats = ScaleneStatistics()
    stats.elapsed_time = 2.0
    stats.cpu_stats.total_cpu_samples = 1.0
    fname = Filename(str(train))
    gpu_fname = gpu_stat_filename(train)
    stats.cpu_stats.cpu_samples[fname] = 1.0
    stats.cpu_stats.cpu_samples_c[fname][LineNumber(1)] = 1.0
    stats.gpu_stats.gpu_kernel_time[gpu_fname][LineNumber(1)] = 0.25
    stats.gpu_stats.gpu_counter_samples[gpu_fname][LineNumber(1)] = {
        "dram__throughput.avg.pct_of_peak_sustained_active": 100.0,
    }
    stats.gpu_stats.gpu_counter_kernel_count[gpu_fname][LineNumber(1)] = {
        "dram__throughput.avg.pct_of_peak_sustained_active": 1.0,
    }

    json_out = ScaleneJSON()
    json_out.gpu_pm_enabled = True
    json_out.gpu_pm_precise = True
    json_out.gpu_pm_mode = GPU_PM_MODE_RANGE
    profile = json_out.output_profiles(
        program=fname,
        stats=stats,
        pid=0,
        profile_this_code=lambda _f, _l: True,
        python_alias_dir=tmp_path,
        program_path=fname,
        entrypoint_dir=str(tmp_path),
        program_args=None,
        profile_memory=False,
    )
    assert profile.get("cupti_gpu") is True
    assert profile.get("gpu_pm_mode") == GPU_PM_MODE_RANGE
    assert profile.get("cupti_pm_sampling") is False
    assert profile.get("cupti_range_profiling") is True
    lines = profile["files"][str(train)]["lines"]
    cupti_line = next(l for l in lines if l.get("n_gpu_kernel_time_sec", 0) > 0)
    assert cupti_line.get("gpu_counter_precision") == GPU_COUNTER_PRECISION_EXACT


def test_json_profile_range_mode_exact_with_sass_counters(tmp_path: Path) -> None:
    train = tmp_path / "train.py"
    train.write_text("x = 1\n", encoding="utf-8")

    stats = ScaleneStatistics()
    stats.elapsed_time = 2.0
    stats.cpu_stats.total_cpu_samples = 1.0
    fname = Filename(str(train))
    gpu_fname = gpu_stat_filename(train)
    stats.cpu_stats.cpu_samples[fname] = 1.0
    stats.cpu_stats.cpu_samples_c[fname][LineNumber(1)] = 1.0
    stats.gpu_stats.gpu_kernel_time[gpu_fname][LineNumber(1)] = 0.25
    stats.gpu_stats.gpu_counter_samples[gpu_fname][LineNumber(1)] = {
        "dram__throughput.avg.pct_of_peak_sustained_active": 100.0,
        GPU_COUNTER_DRAM_BYTES: 1_000_000_000.0,
        GPU_COUNTER_FFMA_OPS: 2_500_000_000.0,
    }
    stats.gpu_stats.gpu_counter_kernel_count[gpu_fname][LineNumber(1)] = {
        "dram__throughput.avg.pct_of_peak_sustained_active": 1.0,
        GPU_COUNTER_DRAM_BYTES: 1.0,
        GPU_COUNTER_FFMA_OPS: 1.0,
    }

    json_out = ScaleneJSON()
    json_out.gpu_pm_enabled = True
    json_out.gpu_pm_precise = True
    json_out.gpu_pm_mode = GPU_PM_MODE_RANGE
    profile = json_out.output_profiles(
        program=fname,
        stats=stats,
        pid=0,
        profile_this_code=lambda _f, _l: True,
        python_alias_dir=tmp_path,
        program_path=fname,
        entrypoint_dir=str(tmp_path),
        program_args=None,
        profile_memory=False,
    )
    lines = profile["files"][str(train)]["lines"]
    cupti_line = next(l for l in lines if l.get("n_gpu_kernel_time_sec", 0) > 0)
    assert cupti_line.get("n_gpu_ai_source") == "counters"
    assert cupti_line.get("gpu_counter_precision") == GPU_COUNTER_PRECISION_EXACT
