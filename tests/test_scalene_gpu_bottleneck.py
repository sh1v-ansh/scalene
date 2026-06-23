"""Unit tests for CUPTI GPU bottleneck classification."""

from __future__ import annotations

from scalene.scalene_gpu_bottleneck import (
    GPU_BOTTLENECK_COMPUTE,
    GPU_BOTTLENECK_LAUNCH,
    GPU_BOTTLENECK_MEMORY,
    GPU_BOTTLENECK_OCCUPANCY,
    GPU_BOTTLENECK_SYNC,
    classify_gpu_bottleneck,
    format_gpu_bottleneck,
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


class TestFormatGpuBottleneck:
    def test_format_gpu_bottleneck(self) -> None:
        assert format_gpu_bottleneck(GPU_BOTTLENECK_MEMORY) == "mem"
