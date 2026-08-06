"""Tests for hybrid static/dynamic GPU arithmetic intensity."""

from __future__ import annotations

import pytest

from scalene.scalene_gpu_bottleneck import GPU_AI_SOURCE_SASS_STATIC
from scalene.scalene_gpu_sass_flops import (
    GpuKernelLaunchRecord,
    estimate_gemm_static_ai,
    estimate_static_flops_from_sass,
    flops_per_thread_from_sass,
    hybrid_arithmetic_intensity,
    parse_kernel_meta,
)
from scalene.scalene_statistics import (
    Filename,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BYTES,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FLOPS_PCT_ELAPSED,
    GPU_COUNTER_TENSOR_CORE_PCT,
    GPUStatistics,
    LineNumber,
)


def test_parse_kernel_meta() -> None:
    name, grid, block = parse_kernel_meta(
        {"name": "cutlass_gemm", "grid": (128, 1, 1), "block": (256, 1, 1)}
    )
    assert name == "cutlass_gemm"
    assert grid == (128, 1, 1)
    assert block == (256, 1, 1)


def test_flops_per_thread_from_sass() -> None:
    sass = """
    /*0008*/ FFMA R0, R1, R2, R0;
    /*0010*/ FADD R3, R4, R5;
    """
    assert flops_per_thread_from_sass(sass) == 3.0


def test_estimate_static_flops_from_sass() -> None:
    sass = "/*0008*/ FFMA R0, R1, R2, R0;\n"
    flops = estimate_static_flops_from_sass(sass, (10, 1, 1), (32, 1, 1))
    assert flops == 2.0 * 10 * 32


def test_hybrid_arithmetic_intensity_uses_line_bytes(monkeypatch) -> None:
    monkeypatch.setattr(
        "scalene.scalene_gpu_sass_flops.aggregate_line_static_flops",
        lambda _launches: 400.0,
    )
    launches = [
        GpuKernelLaunchRecord(
            name="test_kernel",
            grid=(1, 1, 1),
            block=(1, 1, 1),
            duration_ns=1_000_000,
            dram_bytes=0.0,
        )
    ]
    ai, static_flops, bytes_used = hybrid_arithmetic_intensity(launches, line_dram_bytes=200.0)
    assert static_flops == 400.0
    assert bytes_used == 200.0
    assert ai == 2.0


def test_record_kernel_stores_launch_catalog() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    meta = {"name": "volta884gemm", "grid": (64, 1, 1), "block": (128, 1, 1)}
    gpu.record_kernel(
        fname,
        lineno,
        500_000,
        {GPU_COUNTER_DRAM_BYTES: 1_000_000.0},
        meta=meta,
    )
    assert len(gpu.gpu_kernel_launches[fname][lineno]) == 1
    launch = gpu.gpu_kernel_launches[fname][lineno][0]
    assert launch.name == "volta884gemm"
    assert launch.dram_bytes == 1_000_000.0


def test_effective_tensor_core_pct_separate_from_flops() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.record_kernel(
        fname,
        lineno,
        1_000_000,
        {GPU_COUNTER_TENSOR_CORE_PCT: 22.0},
    )
    assert gpu.effective_tensor_core_pct(fname, lineno) == 22.0
    assert gpu.effective_flops_pct(fname, lineno) == 0.0


def test_tensor_core_underutilized() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.record_kernel(
        fname,
        lineno,
        1_000_000,
        {
            GPU_COUNTER_TENSOR_CORE_PCT: 8.0,
            GPU_COUNTER_FLOPS_PCT: 55.0,
        },
    )
    assert gpu.tensor_core_underutilized(fname, lineno) is True


def test_tensor_core_underutilized_forward_line() -> None:
    gpu = GPUStatistics()
    fname = Filename("test/resnet50.py")
    lineno = LineNumber(40)
    for i in range(8):
        counters = {GPU_COUNTER_TENSOR_CORE_PCT: 5.0} if i == 0 else {}
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            counters,
            meta={"name": f"cudnn_conv_{i}", "grid": (1, 1, 1), "block": (1, 1, 1)},
        )
    assert gpu.line_is_multi_kernel_forward(fname, lineno) is True
    assert gpu.tensor_core_underutilized(fname, lineno) is True


def test_estimate_gemm_static_ai(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    launches = [
        GpuKernelLaunchRecord(
            name="cutlass_gemm_kernel",
            grid=(1, 1, 1),
            block=(1, 1, 1),
            duration_ns=1,
            dram_bytes=0.0,
        )
    ]
    cumulative_bytes = 408.0e6 * 5.0
    ai = estimate_gemm_static_ai(launches, cumulative_bytes, bytes_replay_count=5)
    naive = (2.0 * 4096**3) / 408.0e6
    assert ai == pytest.approx(naive, rel=0.01)


def test_estimate_gemm_static_ai_infers_replays(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    launches = [
        GpuKernelLaunchRecord(
            name="cutlass_gemm_kernel",
            grid=(1, 1, 1),
            block=(1, 1, 1),
            duration_ns=1,
            dram_bytes=0.0,
        )
    ]
    cumulative_bytes = 2038.0e6
    ai = estimate_gemm_static_ai(launches, cumulative_bytes, bytes_replay_count=0)
    naive = (2.0 * 4096**3) / 408.0e6
    assert ai == pytest.approx(naive, rel=0.05)


def test_set_line_pm_counters_infers_replay_count() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {GPU_COUNTER_DRAM_BYTES: 2453.0e6},
        from_range=True,
        range_meta={"bytes_replay_count": 0},
    )
    assert gpu.gpu_range_bytes_replay_count[fname][lineno] >= 5


def test_range_achieved_dram_pct_without_kernel_count(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 1.213398637
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {GPU_COUNTER_DRAM_BYTES: 2455176192.0},
        from_range=True,
    )
    pct = gpu.effective_dram_bw_pct(fname, lineno, 504.0)
    assert pct == pytest.approx(13.4, rel=0.15)


def test_pm_active_bw_saturation_not_exported() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.gpu_counter_samples[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 100.0
    gpu.gpu_counter_kernel_count[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 1.0
    assert gpu.effective_dram_bw_pct(fname, lineno, 504.0) == 0.0
    assert gpu.effective_dram_bw_pct(
        fname, lineno, 504.0, for_roofline=True
    ) == pytest.approx(100.0)


def test_range_achieved_dram_pct() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 1.22
    gpu.gpu_kernel_count[fname][lineno] = 200.0
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {GPU_COUNTER_DRAM_BYTES: 2453.0e6},
        from_range=True,
        range_meta={"bytes_replay_count": 6},
    )
    pct = gpu.effective_dram_bw_pct(fname, lineno, 504.0)
    assert pct == pytest.approx(13.5, rel=0.15)


def test_range_estimated_sm_pct_from_gemm(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_fp32_flops_per_sec = 30.4e12
    gpu.gpu_kernel_time[fname][lineno] = 1.22
    gpu.gpu_kernel_count[fname][lineno] = 200.0
    gpu.record_kernel(
        fname,
        lineno,
        6_000_000,
        meta={"name": "cutlass_gemm", "grid": (1, 1, 1), "block": (1, 1, 1)},
    )
    gpu.set_line_pm_counters(fname, lineno, {}, from_range=True)
    pct, is_proxy = gpu.effective_flops_pct_detail(fname, lineno)
    assert is_proxy is True
    assert pct == pytest.approx(75.0, rel=0.15)


def test_range_estimated_sm_without_launch_catalog(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_fp32_flops_per_sec = 30.4e12
    gpu.gpu_kernel_time[fname][lineno] = 1.22
    gpu.gpu_kernel_count[fname][lineno] = 200.0
    gpu.set_line_pm_counters(fname, lineno, {}, from_range=True)
    pct, is_proxy = gpu.effective_flops_pct_detail(fname, lineno)
    assert is_proxy is True
    assert pct > 50.0


def test_set_line_pm_counters_range_metadata() -> None:
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {GPU_COUNTER_DRAM_BYTES: 100.0, GPU_COUNTER_FLOPS_PCT_ELAPSED: 80.0},
        from_range=True,
        range_meta={"bytes_replay_count": 5},
    )
    assert gpu.gpu_line_range_exact[fname][lineno] is True
    assert gpu.gpu_range_bytes_replay_count[fname][lineno] == 5
    assert gpu.effective_flops_pct(fname, lineno) == pytest.approx(80.0)


def test_arithmetic_intensity_sass_static_when_hybrid_enabled(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SCALENE_GPU_HYBRID_AI", "1")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    sass = "/*0008*/ FFMA R0, R1, R2, R0;\n"
    from scalene.scalene_gpu_sass_flops import estimate_static_flops

    grid = (50, 1, 1)
    block = (32, 1, 1)
    static = estimate_static_flops_from_sass(sass, grid, block)
    monkeypatch.setattr(
        "scalene.scalene_gpu_sass_flops.estimate_static_flops",
        lambda name, g, b, **kw: static if g == grid else 0.0,
    )
    gpu.record_kernel(
        fname,
        lineno,
        1_000_000,
        {GPU_COUNTER_DRAM_BYTES: static / 10.0},
        meta={"name": "k", "grid": grid, "block": block},
    )
    ai, source = gpu.arithmetic_intensity_detail(fname, lineno)
    assert source == GPU_AI_SOURCE_SASS_STATIC
    assert ai == 10.0


def test_arithmetic_intensity_gemm_sass_static(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_HYBRID_AI", "1")
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.record_kernel(
        fname,
        lineno,
        1_000_000,
        meta={"name": "cutlass_gemm", "grid": (1, 1, 1), "block": (1, 1, 1)},
    )
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {GPU_COUNTER_DRAM_BYTES: 408.0e6 * 4.0},
        from_range=True,
        range_meta={"bytes_replay_count": 4},
    )
    ai, source = gpu.arithmetic_intensity_detail(fname, lineno)
    assert source == GPU_AI_SOURCE_SASS_STATIC
    assert ai == pytest.approx((2.0 * 4096**3) / 408.0e6, rel=0.01)


def test_pm_estimate_dram_bytes_from_bw(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 1.14
    gpu.gpu_counter_samples[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 13.7
    gpu.gpu_counter_kernel_count[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 1.0
    gpu.gpu_kernel_count[fname][lineno] = 200.0
    gpu.record_kernel(
        fname,
        lineno,
        1_000_000,
        meta={"name": "cutlass_gemm", "grid": (1, 1, 1), "block": (1, 1, 1)},
    )
    cumulative, estimated = gpu.estimate_dram_bytes_from_pm(fname, lineno, 504.0)
    assert estimated is True
    assert cumulative == pytest.approx(79.0e9, rel=0.15)


def test_pm_hybrid_ai_without_byte_counter(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_HYBRID_AI", "1")
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "4096")
    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(7)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 1.14
    gpu.gpu_counter_samples[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 13.7
    gpu.gpu_counter_kernel_count[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 1.0
    gpu.record_kernel(
        fname,
        lineno,
        6_000_000,
        meta={"name": "cutlass_gemm", "grid": (1, 1, 1), "block": (1, 1, 1)},
    )
    ai, source = gpu.arithmetic_intensity_detail(fname, lineno)
    assert source == GPU_AI_SOURCE_SASS_STATIC
    assert ai == pytest.approx(334.0, rel=0.15)
    cumulative, per_replay, replays, est = gpu.effective_dram_bytes_detail(
        fname, lineno, 504.0
    )
    assert est is True
    assert replays == 200
    assert per_replay == pytest.approx(395.0e6, rel=0.15)


def test_range_forward_bw_suppressed_on_multi_kernel_line(monkeypatch) -> None:
    from scalene.scalene_statistics import GPU_COUNTER_DRAM_BW_PCT_ELAPSED

    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(33)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 5.7
    gpu.gpu_kernel_count[fname][lineno] = 4000.0
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {
            GPU_COUNTER_DRAM_BYTES: 11.1e9,
            GPU_COUNTER_DRAM_BW_PCT_ELAPSED: 100.0,
        },
        from_range=True,
        range_meta={"bytes_replay_count": 128},
    )
    for i in range(8):
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            meta={"name": f"cudnn_conv_{i}", "grid": (1, 1, 1), "block": (1, 1, 1)},
        )
    assert gpu.line_is_multi_kernel_forward(fname, lineno) is True
    assert gpu.effective_dram_bw_pct(fname, lineno, 504.0) == 0.0


def test_forward_elapsed_dram_bw_suppressed(monkeypatch) -> None:
    from scalene.scalene_statistics import GPU_COUNTER_DRAM_BW_PCT_ELAPSED

    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("test/cupti_torchbench/resnet50_infer.py")
    lineno = LineNumber(33)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 5.7
    gpu.gpu_kernel_count[fname][lineno] = 4000.0
    gpu.gpu_counter_samples[fname][lineno][GPU_COUNTER_DRAM_BW_PCT_ELAPSED] = 58.9
    gpu.gpu_counter_kernel_count[fname][lineno][GPU_COUNTER_DRAM_BW_PCT_ELAPSED] = 1.0
    for i in range(8):
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            meta={"name": f"cudnn_conv_{i}", "grid": (1, 1, 1), "block": (1, 1, 1)},
        )
    assert gpu.effective_dram_bw_pct(fname, lineno, 504.0) == 0.0


def test_forward_line_suppresses_pm_byte_estimate(monkeypatch) -> None:
    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(33)
    gpu.peak_dram_gbps = 504.0
    gpu.gpu_kernel_time[fname][lineno] = 5.7
    gpu.gpu_counter_samples[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 58.4
    gpu.gpu_counter_kernel_count[fname][lineno][GPU_COUNTER_DRAM_BW_PCT] = 1.0
    gpu.gpu_kernel_count[fname][lineno] = 4000.0
    for i in range(8):
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            meta={
                "name": f"cudnn_conv_{i}",
                "grid": (1, 1, 1),
                "block": (1, 1, 1),
            },
        )
    assert gpu.line_is_multi_kernel_forward(fname, lineno) is True
    assert not gpu.line_hybrid_pm_bytes_eligible(fname, lineno)
    cumulative, estimated = gpu.estimate_dram_bytes_from_pm(fname, lineno, 504.0)
    assert cumulative == 0.0
    assert estimated is False
    assert gpu.effective_dram_bw_pct(fname, lineno, 504.0) == 0.0
    ai, source = gpu.arithmetic_intensity_detail(fname, lineno)
    assert ai == 0.0
    assert source == ""


def test_forward_range_roofline_ai_suppressed(monkeypatch) -> None:
    from scalene.scalene_statistics import (
        GPU_COUNTER_DRAM_BW_PCT_ELAPSED,
        GPU_COUNTER_TENSOR_CORE_PCT,
    )

    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "200")
    gpu = GPUStatistics()
    fname = Filename("train.py")
    lineno = LineNumber(33)
    gpu.peak_dram_gbps = 504.0
    gpu.peak_fp32_flops_per_sec = 30.4e12
    gpu.gpu_kernel_time[fname][lineno] = 5.7
    gpu.gpu_kernel_count[fname][lineno] = 4000.0
    gpu.set_line_pm_counters(
        fname,
        lineno,
        {
            GPU_COUNTER_DRAM_BYTES: 11.1e9,
            GPU_COUNTER_DRAM_BW_PCT_ELAPSED: 100.0,
            GPU_COUNTER_TENSOR_CORE_PCT: 42.8,
        },
        from_range=True,
        range_meta={"bytes_replay_count": 128},
    )
    for i in range(6):
        gpu.record_kernel(
            fname,
            lineno,
            1_000_000,
            meta={"name": f"conv_{i}", "grid": (1, 1, 1), "block": (1, 1, 1)},
        )
    util_ai = gpu.utilization_roofline_arithmetic_intensity(fname, lineno)
    assert util_ai == 0.0
    ai, _source = gpu.arithmetic_intensity_detail(fname, lineno)
    assert ai <= 500.0