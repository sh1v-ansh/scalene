"""Unit tests for CUPTI GPU bottleneck classification and output helpers."""

from __future__ import annotations

import pytest

from scalene.scalene_gpu_bottleneck import (
    GPU_BOTTLENECK_COMPUTE,
    GPU_BOTTLENECK_LAUNCH,
    GPU_BOTTLENECK_MEMORY,
    GPU_BOTTLENECK_OCCUPANCY,
    GPU_BOTTLENECK_SYNC,
    classify_gpu_bottleneck,
    cupti_line_display_fields,
    format_gpu_bottleneck,
    format_gpu_kernel_time_ms,
)
from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FP32_OPS,
    GPU_COUNTER_SYNC_STALL_RATIO,
    Filename,
    GPUStatistics,
    LineNumber,
)


class TestClassifyGpuBottleneck:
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
            arithmetic_intensity=0.0,
            counters={},
        )
        assert label == GPU_BOTTLENECK_LAUNCH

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
        assert payload["n_gpu_dram_bw_pct"] == pytest.approx(60.0)
        assert payload["n_gpu_flops_pct"] == pytest.approx(20.0)
        assert payload["gpu_bottleneck"] in {
            GPU_BOTTLENECK_MEMORY,
            GPU_BOTTLENECK_COMPUTE,
        }

    def test_cupti_line_display_fields(self) -> None:
        kernel_ms, util, ai, bound = cupti_line_display_fields(
            {
                "n_gpu_kernel_time_sec": 0.5,
                "n_gpu_dram_bw_pct": 72.0,
                "n_gpu_flops_pct": 45.0,
                "n_gpu_arithmetic_intensity": 8.5,
                "gpu_bottleneck": GPU_BOTTLENECK_MEMORY,
            }
        )
        assert kernel_ms == "500"
        assert util == "72/45"
        assert ai == "8.5"
        assert bound == "mem"
