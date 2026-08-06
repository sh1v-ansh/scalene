"""Unit tests for CUPTI GPU bottleneck classification and output helpers."""

from __future__ import annotations

import pytest

from scalene.scalene_gpu_bottleneck import (
    GPU_BOTTLENECK_COMPUTE,
    GPU_BOTTLENECK_LAUNCH,
    GPU_BOTTLENECK_MEMORY,
    GPU_BOTTLENECK_NONE,
    GPU_BOTTLENECK_OCCUPANCY,
    GPU_BOTTLENECK_SYNC,
    CUPTI_PM_MISSING_MARKER,
    GPU_COUNTER_PRECISION_EXACT,
    GPU_COUNTER_PRECISION_SAMPLED,
    GPU_PM_MODE_OFF,
    GPU_PM_MODE_SAMPLED,
    GPU_PM_MODE_MULTIPASS,
    GPU_PM_MODE_RANGE,
    classify_gpu_bottleneck,
    compute_ridge_point,
    cupti_line_display_fields,
    format_gpu_bottleneck,
    format_gpu_kernel_time_ms,
    line_gpu_counter_precision,
    resolve_gpu_pm_mode,
)
from scalene.scalene_gpu_bottleneck import (
    GPU_AI_SOURCE_COUNTERS,
    GPU_AI_SOURCE_INST_PROXY,
    GPU_AI_SOURCE_ROOFLINE,
)
from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BW_PCT_ELAPSED,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FFMA_OPS,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FLOPS_PCT_ELAPSED,
    GPU_COUNTER_FP32_OPS,
    GPU_COUNTER_INST_EXECUTED_SUM,
    GPU_COUNTER_SYNC_STALL_RATIO,
    Filename,
    GPUStatistics,
    LineNumber,
)


class TestClassifyGpuBottleneck:
    def test_compute_ridge_point(self) -> None:
        ridge = compute_ridge_point(20e12, 500.0)
        assert ridge == pytest.approx(40.0)

    def test_sync_from_cpu_gpu_synchronize_count(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=2.0,
            kernel_count=4.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={},
        )
        assert label == GPU_BOTTLENECK_SYNC

    def test_sync_from_warp_stall_ratio(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=2.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={GPU_COUNTER_SYNC_STALL_RATIO: 0.6},
        )
        assert label == GPU_BOTTLENECK_SYNC

    def test_launch_overhead_when_most_kernels_are_short(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=4.0,
            short_kernel_count=3.0,
            kernel_time_sec=0.001,
            arithmetic_intensity=0.0,
            counters={},
        )
        assert label == GPU_BOTTLENECK_LAUNCH

    def test_launch_not_when_gpu_time_is_large(self) -> None:
        """Many short cudnn kernels on a heavy forward line should not be launch-bound."""
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=100.0,
            short_kernel_count=60.0,
            kernel_time_sec=0.5,
            arithmetic_intensity=0.0,
            counters={GPU_COUNTER_DRAM_BW_PCT: 95.0, GPU_COUNTER_FLOPS_PCT: 22.0},
            counters_are_averaged=True,
        )
        assert label != GPU_BOTTLENECK_LAUNCH
        assert label == GPU_BOTTLENECK_MEMORY

    def test_occupancy_when_utilization_is_low(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=2.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={
                GPU_COUNTER_ACHIEVED_OCCUPANCY: 20.0,
                GPU_COUNTER_DRAM_BW_PCT: 10.0,
                GPU_COUNTER_FLOPS_PCT: 5.0,
            },
        )
        assert label == GPU_BOTTLENECK_OCCUPANCY

    def test_memory_from_roofline(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=1.0,
            short_kernel_count=0.0,
            arithmetic_intensity=4.0,
            counters={},
            ridge_point=16.0,
        )
        assert label == GPU_BOTTLENECK_MEMORY

    def test_compute_from_roofline(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=1.0,
            short_kernel_count=0.0,
            arithmetic_intensity=32.0,
            counters={},
            ridge_point=16.0,
        )
        assert label == GPU_BOTTLENECK_COMPUTE

    def test_bw_only_without_flop_does_not_assert_memory(self) -> None:
        """Incomplete multipass (BW% only) must not label memory/compute."""
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={GPU_COUNTER_DRAM_BW_PCT: 100.0},
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=True,
        )
        assert label == GPU_BOTTLENECK_NONE

    def test_dominance_requires_both_throughput_columns(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={
                GPU_COUNTER_DRAM_BW_PCT: 100.0,
                GPU_COUNTER_FLOPS_PCT: 20.0,
            },
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=False,
        )
        assert label == GPU_BOTTLENECK_MEMORY

    def test_estimated_ai_proxy_only_is_uncertain_bound(self) -> None:
        """Occupancy-as-FLOP% without SM throughput must not assert memory/compute."""
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=395.0,
            counters={
                GPU_COUNTER_DRAM_BW_PCT: 100.0,
                GPU_COUNTER_ACHIEVED_OCCUPANCY: 14.0,
            },
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=True,
        )
        assert label == GPU_BOTTLENECK_NONE

    def test_estimated_ai_with_bw_and_flop_does_not_assert_bound(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=11.0,
            counters={
                GPU_COUNTER_DRAM_BW_PCT: 98.0,
                GPU_COUNTER_FLOPS_PCT: 33.0,
            },
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=True,
        )
        assert label == GPU_BOTTLENECK_NONE

    def test_estimated_ai_sm_throughput_uses_ridge(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=12.0,
            counters={
                GPU_COUNTER_DRAM_BW_PCT: 100.0,
                GPU_COUNTER_FLOPS_PCT: 80.0,
            },
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=False,
        )
        assert label == GPU_BOTTLENECK_MEMORY

    def test_elapsed_throughput_pair_prefers_compute(self) -> None:
        label = classify_gpu_bottleneck(
            sync_count=0.0,
            kernel_count=200.0,
            short_kernel_count=0.0,
            arithmetic_intensity=0.0,
            counters={
                GPU_COUNTER_FLOPS_PCT_ELAPSED: 79.7,
                GPU_COUNTER_DRAM_BW_PCT_ELAPSED: 14.7,
            },
            ridge_point=16.0,
            counters_are_averaged=True,
            ai_is_estimated=True,
        )
        assert label == GPU_BOTTLENECK_COMPUTE


class TestGPUStatisticsBottleneck:
    def test_classify_bottleneck_uses_line_counters(self) -> None:
        gpu = GPUStatistics()
        gpu.record_kernel(
            Filename("train.py"),
            LineNumber(10),
            1_000_000,
            {
                GPU_COUNTER_DRAM_BYTES: 200.0,
                GPU_COUNTER_FP32_OPS: 100.0,
                GPU_COUNTER_DRAM_BW_PCT: 80.0,
                GPU_COUNTER_FLOPS_PCT: 10.0,
            },
        )
        assert gpu.classify_bottleneck(Filename("train.py"), LineNumber(10)) in {
            GPU_BOTTLENECK_MEMORY,
            GPU_BOTTLENECK_COMPUTE,
        }


class TestFormatGpuKernelTime:
    def test_format_gpu_kernel_time_ms(self) -> None:
        assert format_gpu_kernel_time_ms(0.0) == ""
        assert format_gpu_kernel_time_ms(0.0005) == "0.500"
        assert format_gpu_kernel_time_ms(0.0036) == "3.60"
        assert format_gpu_kernel_time_ms(0.05) == "50.0"
        assert format_gpu_kernel_time_ms(0.25) == "250"


class TestFormatGpuBottleneck:
    def test_format_gpu_bottleneck(self) -> None:
        assert format_gpu_bottleneck(GPU_BOTTLENECK_MEMORY) == "mem"


class TestCuptiJsonOutput:
    def test_output_profile_line_includes_cupti_fields(self) -> None:
        from scalene.scalene_json import ScaleneJSON
        from scalene.scalene_statistics import ScaleneStatistics

        stats = ScaleneStatistics()
        stats.elapsed_time = 1.0
        fname = Filename("train.py")
        lineno = LineNumber(12)
        stats.gpu_stats.record_kernel(
            fname,
            lineno,
            500_000_000,
            {
                GPU_COUNTER_DRAM_BYTES: 1000.0,
                GPU_COUNTER_FP32_OPS: 2000.0,
                GPU_COUNTER_DRAM_BW_PCT: 60.0,
                GPU_COUNTER_FLOPS_PCT: 20.0,
            },
        )

        payload = ScaleneJSON().output_profile_line(
            fname=fname,
            fname_print=fname,
            line_no=lineno,
            line="y = x @ x",
            stats=stats,
            profile_this_code=lambda _f, _l: True,
            force_print=True,
        )

        assert payload["n_gpu_kernel_time_sec"] == pytest.approx(0.5)
        assert payload["n_gpu_percent"] == pytest.approx(50.0)
        assert payload["n_gpu_arithmetic_intensity"] == pytest.approx(2.0)
        assert payload["n_gpu_ai_source"] == "counters"
        assert payload["n_gpu_dram_bw_pct"] == pytest.approx(60.0)
        assert payload["n_gpu_flops_pct"] == pytest.approx(20.0)
        assert payload["gpu_bottleneck"] in {
            GPU_BOTTLENECK_MEMORY,
            GPU_BOTTLENECK_COMPUTE,
        }

    def test_output_profile_line_cupti_path_case_insensitive(self) -> None:
        """CUPTI stats keyed with normcase must match report file paths on Windows."""
        import sys

        if sys.platform != "win32":
            pytest.skip("Windows path case normalization")

        from scalene.scalene_json import ScaleneJSON
        from scalene.scalene_statistics import ScaleneStatistics, gpu_stat_filename

        stats = ScaleneStatistics()
        stats.elapsed_time = 1.0
        stored = gpu_stat_filename(r"C:\Proj\train.py")
        report = Filename(r"c:\proj\train.py")
        lineno = LineNumber(12)
        stats.gpu_stats.record_kernel(stored, lineno, 500_000_000, {})

        payload = ScaleneJSON().output_profile_line(
            fname=report,
            fname_print=report,
            line_no=lineno,
            line="y = x @ x",
            stats=stats,
            profile_this_code=lambda _f, _l: True,
            force_print=True,
        )
        assert payload["n_gpu_kernel_time_sec"] == pytest.approx(0.5)

    def test_cupti_line_display_fields(self) -> None:
        kernel_ms, bw, flops, ai, bound = cupti_line_display_fields(
            {
                "n_gpu_kernel_time_sec": 0.5,
                "n_gpu_dram_bw_pct": 72.0,
                "n_gpu_flops_pct": 45.0,
                "n_gpu_arithmetic_intensity": 8.5,
                "gpu_bottleneck": GPU_BOTTLENECK_MEMORY,
            }
        )
        assert kernel_ms == "500"
        assert bw == "72"
        assert flops == "45"
        assert ai == "8.5"
        assert bound == "mem"

    def test_cupti_line_display_bw_only(self) -> None:
        _kernel_ms, bw, flops, _ai, _bound = cupti_line_display_fields(
            {
                "n_gpu_dram_bw_pct": 100.0,
                "n_gpu_flops_pct": 0.0,
            }
        )
        assert bw == "100"
        assert flops == ""

    def test_cupti_line_display_bw_only_with_kernel_time(self) -> None:
        _kernel_ms, bw, flops, ai, _bound = cupti_line_display_fields(
            {
                "n_gpu_kernel_time_sec": 1.15,
                "n_gpu_dram_bw_pct": 100.0,
                "n_gpu_flops_pct": 0.0,
            }
        )
        assert bw == "100"
        assert flops == CUPTI_PM_MISSING_MARKER
        assert ai == CUPTI_PM_MISSING_MARKER

    def test_cupti_line_display_sub_one_percent_pm(self) -> None:
        _kernel_ms, bw, flops, _ai, _bound = cupti_line_display_fields(
            {
                "n_gpu_kernel_time_sec": 1.0,
                "n_gpu_dram_bw_pct": 0.5,
                "n_gpu_flops_pct": 15.0,
            }
        )
        assert bw == "0.5"
        assert flops == "15"

    def test_cupti_line_display_pm_unavailable(self) -> None:
        _kernel_ms, bw, flops, ai, _bound = cupti_line_display_fields(
            {
                "n_gpu_kernel_time_sec": 1.15,
                "n_gpu_dram_bw_pct": 0.0,
                "n_gpu_flops_pct": 0.0,
            }
        )
        assert bw == CUPTI_PM_MISSING_MARKER
        assert flops == CUPTI_PM_MISSING_MARKER
        assert ai == CUPTI_PM_MISSING_MARKER


class TestCuptiJsonMetadata:
    def test_resolve_gpu_pm_mode(self) -> None:
        assert resolve_gpu_pm_mode(gpu_pm_enabled=False) == GPU_PM_MODE_OFF
        assert resolve_gpu_pm_mode(gpu_pm_enabled=True) == GPU_PM_MODE_SAMPLED
        assert (
            resolve_gpu_pm_mode(gpu_pm_enabled=True, gpu_pm_multipass=True)
            == GPU_PM_MODE_MULTIPASS
        )
        assert (
            resolve_gpu_pm_mode(gpu_pm_enabled=True, gpu_pm_precise=True)
            == GPU_PM_MODE_RANGE
        )
        assert (
            resolve_gpu_pm_mode(
                gpu_pm_enabled=True, gpu_pm_multipass=True, gpu_pm_precise=True
            )
            == GPU_PM_MODE_RANGE
        )

    def test_line_gpu_counter_precision(self) -> None:
        assert line_gpu_counter_precision(kernel_sec=0.0, has_pm_data=False) == ""
        assert (
            line_gpu_counter_precision(kernel_sec=0.5, has_pm_data=False)
            == GPU_COUNTER_PRECISION_SAMPLED
        )
        assert (
            line_gpu_counter_precision(kernel_sec=0.0, has_pm_data=True)
            == GPU_COUNTER_PRECISION_SAMPLED
        )
        assert (
            line_gpu_counter_precision(
                kernel_sec=0.5,
                has_pm_data=True,
                gpu_pm_mode=GPU_PM_MODE_RANGE,
                ai_source=GPU_AI_SOURCE_COUNTERS,
            )
            == GPU_COUNTER_PRECISION_EXACT
        )
        assert (
            line_gpu_counter_precision(
                kernel_sec=0.5,
                has_pm_data=True,
                gpu_pm_mode=GPU_PM_MODE_RANGE,
                ai_source=GPU_AI_SOURCE_INST_PROXY,
            )
            == GPU_COUNTER_PRECISION_EXACT
        )


class TestGPUStatisticsAIQuality:
    def test_inst_executed_proxy_not_exact_counters(self) -> None:
        gpu = GPUStatistics()
        gpu.gpu_counter_samples["m.py"][10][GPU_COUNTER_DRAM_BYTES] = 1e10
        gpu.gpu_counter_samples["m.py"][10][GPU_COUNTER_INST_EXECUTED_SUM] = 9e8
        ai, source = gpu.arithmetic_intensity_detail("m.py", 10)
        assert ai == pytest.approx(0.09)
        assert source == GPU_AI_SOURCE_INST_PROXY

    def test_sass_ops_preferred_over_inst_executed(self) -> None:
        gpu = GPUStatistics()
        gpu.gpu_counter_samples["m.py"][10][GPU_COUNTER_DRAM_BYTES] = 1000.0
        gpu.gpu_counter_samples["m.py"][10][GPU_COUNTER_FP32_OPS] = 200.0
        gpu.gpu_counter_samples["m.py"][10][GPU_COUNTER_INST_EXECUTED_SUM] = 50.0
        ai, source = gpu.arithmetic_intensity_detail("m.py", 10)
        assert ai == pytest.approx(0.2)
        assert source == GPU_AI_SOURCE_COUNTERS

    def test_fill_missing_pm_from_sibling_lines(self) -> None:
        gpu = GPUStatistics()
        fname = Filename("train.py")
        gpu.gpu_kernel_time[fname][40] = 2.0
        gpu.gpu_kernel_time[fname][42] = 2.5
        gpu.gpu_counter_samples[fname][40][GPU_COUNTER_DRAM_BW_PCT] = 98.0
        gpu.gpu_counter_kernel_count[fname][40][GPU_COUNTER_DRAM_BW_PCT] = 1.0
        gpu.gpu_counter_samples[fname][42][GPU_COUNTER_FLOPS_PCT] = 51.0
        gpu.gpu_counter_kernel_count[fname][42][GPU_COUNTER_FLOPS_PCT] = 1.0
        gpu.fill_missing_pm_from_sibling_lines()
        assert gpu.average_counter(fname, 42, GPU_COUNTER_DRAM_BW_PCT) == pytest.approx(
            98.0
        )
        assert gpu.average_counter(fname, 40, GPU_COUNTER_FLOPS_PCT) == pytest.approx(
            51.0
        )

    def test_fill_missing_pm_file_wide_when_warmup_is_far(self) -> None:
        """BW% on warmup backward (33) should fill training backward (42)."""
        gpu = GPUStatistics()
        fname = Filename("train.py")
        gpu.gpu_kernel_time[fname][33] = 0.05
        gpu.gpu_kernel_time[fname][42] = 2.7
        gpu.gpu_counter_samples[fname][33][GPU_COUNTER_DRAM_BW_PCT] = 94.0
        gpu.gpu_counter_kernel_count[fname][33][GPU_COUNTER_DRAM_BW_PCT] = 1.0
        gpu.gpu_counter_samples[fname][42][GPU_COUNTER_FLOPS_PCT] = 52.0
        gpu.gpu_counter_kernel_count[fname][42][GPU_COUNTER_FLOPS_PCT] = 1.0
        gpu.fill_missing_pm_from_sibling_lines()
        assert gpu.average_counter(fname, 42, GPU_COUNTER_DRAM_BW_PCT) == pytest.approx(
            94.0
        )
