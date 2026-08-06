"""GPU bottleneck classification from CUPTI per-line statistics.

CUPTI exposes two layers of GPU data:

  * **Activity API (kernel time)** — one record per finished kernel; reliable
    even on short programs. Always surfaced via ``n_gpu_kernel_time_sec`` and
    the ``_GPUms`` CLI/GUI column.
  * **PM Sampling (BW/F, AI, roofline)** — periodic hardware counters; may be
    empty on very short runs or when sampling misses overlapping kernels.

Priority order for bottlenecks (highest first): synchronization, launch
overhead, occupancy, memory (roofline), compute (roofline).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from scalene.scalene_statistics import (
    GPU_COUNTER_ACHIEVED_OCCUPANCY,
    GPU_COUNTER_ATOMIC_STALL_RATIO,
    GPU_COUNTER_DRAM_BW_PCT,
    GPU_COUNTER_DRAM_BW_PCT_ELAPSED,
    GPU_COUNTER_FLOPS_PCT,
    GPU_COUNTER_FLOPS_PCT_ELAPSED,
    GPU_COUNTER_SYNC_STALL_RATIO,
    GPU_COUNTER_TENSOR_CORE_PCT,
    GPU_COUNTER_TENSOR_CORE_PCT_ALT,
)

# Bottleneck labels stored in profiles and shown in CLI/JSON output.
GPU_BOTTLENECK_SYNC = "sync"
GPU_BOTTLENECK_LAUNCH = "launch"
GPU_BOTTLENECK_OCCUPANCY = "occupancy"
GPU_BOTTLENECK_MEMORY = "memory"
GPU_BOTTLENECK_COMPUTE = "compute"
GPU_BOTTLENECK_NONE = ""

# Heuristic thresholds; PM counter availability varies by GPU generation.
STALL_RATIO_THRESHOLD = 0.25
OCCUPANCY_LOW_PCT = 50.0
UTIL_LOW_PCT = 30.0
SHORT_KERNEL_FRACTION = 0.5
SYNC_TO_KERNEL_RATIO = 0.25
UTIL_DOMINANCE_RATIO = 1.25
# Fallback ridge point (FLOP/byte) when peak FLOPS and peak DRAM BW are unknown.
DEFAULT_RIDGE_POINT = 16.0

# How arithmetic intensity was derived (exported in profile JSON per line).
GPU_AI_SOURCE_COUNTERS = "counters"
GPU_AI_SOURCE_ROOFLINE = "estimated_roofline"
# Static SASS FLOPs / measured DRAM bytes (hybrid AI, §20).
GPU_AI_SOURCE_SASS_STATIC = "sass_static"
# inst_executed / bytes — not FLOPs; do not tag as exact or use for roofline bound.
GPU_AI_SOURCE_INST_PROXY = "inst_instruction_proxy"
GPU_AI_SOURCE_NONE = ""

# Launch bound only when most kernels are short *and* total GPU time is tiny.
LAUNCH_BOUND_MAX_KERNEL_SEC = 0.050  # 50 ms; override via SCALENE_GPU_LAUNCH_MAX_MS

# Reject counter AI when it diverges this much from utilization roofline estimate.
GPU_AI_MAX_COUNTER_ROOFLINE_RATIO = 5.0

# Tensor-core throughput below this % of peak suggests TC underutilization when SM is busy.
TENSOR_CORE_LOW_PCT = 15.0
TENSOR_CORE_UNDERUTIL_SM_MIN_PCT = 25.0


def _launch_bound_max_kernel_sec() -> float:
    import os

    raw = os.environ.get("SCALENE_GPU_LAUNCH_MAX_MS", "")
    if not raw:
        return LAUNCH_BOUND_MAX_KERNEL_SEC
    try:
        ms = float(raw)
        return ms / 1000.0 if ms > 0.0 else LAUNCH_BOUND_MAX_KERNEL_SEC
    except ValueError:
        return LAUNCH_BOUND_MAX_KERNEL_SEC


def ai_source_is_trusted_for_roofline(ai_source: str) -> bool:
    """True when AI may drive roofline memory vs compute bound labels."""
    return ai_source in (GPU_AI_SOURCE_COUNTERS, GPU_AI_SOURCE_SASS_STATIC)


def counter_ai_diverges_from_roofline(
    counter_ai: float,
    roofline_ai: float,
    max_ratio: float = GPU_AI_MAX_COUNTER_ROOFLINE_RATIO,
) -> bool:
    if counter_ai <= 0.0 or roofline_ai <= 0.0:
        return False
    ratio = counter_ai / roofline_ai
    return ratio > max_ratio or ratio < 1.0 / max_ratio


def compute_ridge_point(
    peak_fp32_flops_per_sec: float, peak_dram_gbps: float
) -> Optional[float]:
    """Device balance point (FLOP/byte) for roofline memory vs compute."""
    if peak_fp32_flops_per_sec <= 0.0 or peak_dram_gbps <= 0.0:
        return None
    return peak_fp32_flops_per_sec / (peak_dram_gbps * 1e9)


def _counter_mean(
    counters: Mapping[str, float],
    kernel_count: float,
    counters_are_averaged: bool,
    *names: str,
) -> float:
    for name in names:
        if name not in counters:
            continue
        if counters_are_averaged:
            return counters[name]
        if kernel_count <= 0.0:
            return 0.0
        return counters[name] / kernel_count
    return 0.0


def resolve_compute_throughput_pct(
    counters: Mapping[str, float],
    kernel_count: float,
    counters_are_averaged: bool,
) -> Tuple[float, bool]:
    """Return (compute %, True when the value is an occupancy proxy)."""
    sm = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_FLOPS_PCT
    )
    if sm > 0.0:
        return sm, False
    sm_el = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_FLOPS_PCT_ELAPSED
    )
    if sm_el > 0.0:
        return sm_el, False
    for name in (GPU_COUNTER_TENSOR_CORE_PCT, GPU_COUNTER_TENSOR_CORE_PCT_ALT):
        tensor = _counter_mean(
            counters, kernel_count, counters_are_averaged, name
        )
        if tensor > 0.0:
            return tensor, False
    occ = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_ACHIEVED_OCCUPANCY
    )
    if occ > 0.0:
        return occ, True
    return 0.0, False


def resolve_dram_throughput_pct(
    counters: Mapping[str, float],
    kernel_count: float,
    counters_are_averaged: bool,
    *,
    prefer_elapsed: bool = False,
) -> float:
    """Return DRAM throughput % (active preferred unless ``prefer_elapsed``)."""
    active = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_DRAM_BW_PCT
    )
    elapsed = _counter_mean(
        counters,
        kernel_count,
        counters_are_averaged,
        GPU_COUNTER_DRAM_BW_PCT_ELAPSED,
    )
    if prefer_elapsed:
        if elapsed > 0.0:
            return elapsed
        return active
    if active > 0.0:
        return active
    return elapsed


def classify_gpu_bottleneck(
    *,
    sync_count: float,
    kernel_count: float,
    short_kernel_count: float,
    kernel_time_sec: float = 0.0,
    arithmetic_intensity: float,
    counters: Mapping[str, float],
    ridge_point: Optional[float] = None,
    counters_are_averaged: bool = False,
    ai_is_estimated: bool = False,
) -> str:
    """Return a bottleneck label for one source line, or ``\"\"`` if unknown."""
    sync_stall = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_SYNC_STALL_RATIO
    )
    atomic_stall = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_ATOMIC_STALL_RATIO
    )

    if sync_stall >= STALL_RATIO_THRESHOLD or atomic_stall >= STALL_RATIO_THRESHOLD:
        return GPU_BOTTLENECK_SYNC

    if sync_count > 0 and (
        kernel_count <= 0 or sync_count >= max(1.0, kernel_count * SYNC_TO_KERNEL_RATIO)
    ):
        return GPU_BOTTLENECK_SYNC

    if (
        kernel_count > 0
        and short_kernel_count / kernel_count >= SHORT_KERNEL_FRACTION
        and kernel_time_sec < _launch_bound_max_kernel_sec()
    ):
        return GPU_BOTTLENECK_LAUNCH

    occupancy = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_ACHIEVED_OCCUPANCY
    )
    compute_pct, flops_is_proxy = resolve_compute_throughput_pct(
        counters, kernel_count, counters_are_averaged
    )
    sm_elapsed = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_FLOPS_PCT_ELAPSED
    )
    dram_elapsed = _counter_mean(
        counters, kernel_count, counters_are_averaged, GPU_COUNTER_DRAM_BW_PCT_ELAPSED
    )
    use_elapsed_pair = sm_elapsed > 0.0 and dram_elapsed > 0.0
    dram_bw = resolve_dram_throughput_pct(
        counters,
        kernel_count,
        counters_are_averaged,
        prefer_elapsed=use_elapsed_pair,
    )
    if use_elapsed_pair:
        compute_pct = sm_elapsed
        if sm_elapsed >= dram_elapsed * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_COMPUTE
        if dram_elapsed >= sm_elapsed * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_MEMORY

    if (
        occupancy > 0.0
        and occupancy < OCCUPANCY_LOW_PCT
        and dram_bw < UTIL_LOW_PCT
        and compute_pct < UTIL_LOW_PCT
    ):
        return GPU_BOTTLENECK_OCCUPANCY

    ridge = DEFAULT_RIDGE_POINT if ridge_point is None else ridge_point
    if arithmetic_intensity > 0.0 and ridge > 0.0 and not ai_is_estimated:
        if arithmetic_intensity < ridge:
            return GPU_BOTTLENECK_MEMORY
        return GPU_BOTTLENECK_COMPUTE

    if flops_is_proxy and ai_is_estimated:
        return GPU_BOTTLENECK_NONE

    if not ai_is_estimated and dram_bw > 0.0 and compute_pct > 0.0:
        if dram_bw >= compute_pct * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_MEMORY
        if compute_pct >= dram_bw * UTIL_DOMINANCE_RATIO:
            return GPU_BOTTLENECK_COMPUTE

    return GPU_BOTTLENECK_NONE


def format_gpu_bottleneck(label: str) -> str:
    """Short CLI-friendly text for a bottleneck label."""
    return {
        GPU_BOTTLENECK_SYNC: "sync",
        GPU_BOTTLENECK_LAUNCH: "launch",
        GPU_BOTTLENECK_OCCUPANCY: "occ",
        GPU_BOTTLENECK_MEMORY: "mem",
        GPU_BOTTLENECK_COMPUTE: "cmp",
    }.get(label, "")


# Extra CLI column width when CUPTI columns are shown: GPUms + BW% + FLOP% + AI + bound.
CUPTI_CLI_EXTRA_WIDTH = 28

# Shown in BW%/FLOP%/AI when kernels ran but PM did not produce this metric.
CUPTI_PM_MISSING_MARKER = "*"
CUPTI_PM_MISSING_HINT = (
    "GPU kernels ran on this line but this PM metric was not collected "
    "(PM disabled with --no-gpu-pm, insufficient samples, missing privileges, "
    "or not selected in this profiling run)."
)


def format_pm_throughput_pct(pct: float, kernel_sec: float = 0.0) -> str:
    """Format one PM throughput column; * if kernels ran but this metric is missing."""
    if pct > 0.0:
        if pct >= 10.0:
            return f"{pct:.0f}"
        return f"{pct:.1f}"
    if kernel_sec > 0.0:
        return CUPTI_PM_MISSING_MARKER
    return ""


def format_gpu_kernel_time_ms(kernel_sec: float) -> str:
    """Format CUPTI kernel time for CLI/GUI (milliseconds, empty when zero).

    Kernel time comes from the Activity API (one record per finished kernel) and
    is available even on short programs. PM Sampling counters may still be empty.
    """
    if kernel_sec <= 0:
        return ""
    ms = kernel_sec * 1000.0
    if ms >= 100:
        return f"{ms:.0f}"
    if ms >= 10:
        return f"{ms:.1f}"
    if ms >= 1:
        return f"{ms:.2f}"
    return f"{ms:.3f}"


def _ai_precision_suffix(line_info: Mapping[str, Any]) -> str:
    ai = float(line_info.get("n_gpu_arithmetic_intensity", 0) or 0)
    if ai <= 0.0:
        return ""
    ai_source = str(line_info.get("n_gpu_ai_source", "") or "")
    if ai_source == GPU_AI_SOURCE_INST_PROXY:
        return "~"
    if line_info.get("gpu_counter_precision") == "exact":
        return "†"
    if ai_source == GPU_AI_SOURCE_ROOFLINE:
        return "~"
    if ai_source == GPU_AI_SOURCE_COUNTERS:
        return "†"
    return ""


def cupti_line_display_fields(
    line_info: Mapping[str, Any],
) -> Tuple[str, str, str, str, str]:
    """Return ``(kernel_ms, bw_pct, flop_pct, ai, bottleneck)`` strings for CLI/GUI rows."""
    kernel_sec = float(line_info.get("n_gpu_kernel_time_sec", 0) or 0)
    kernel_ms = format_gpu_kernel_time_ms(kernel_sec)
    bw = format_pm_throughput_pct(
        float(line_info.get("n_gpu_dram_bw_pct", 0) or 0), kernel_sec
    )
    flops = format_pm_throughput_pct(
        float(line_info.get("n_gpu_flops_pct", 0) or 0), kernel_sec
    )
    ai = float(line_info.get("n_gpu_arithmetic_intensity", 0) or 0)
    if ai > 0:
        ai_str = f"{ai:.1f}{_ai_precision_suffix(line_info)}"
    elif kernel_sec > 0:
        ai_str = CUPTI_PM_MISSING_MARKER
    else:
        ai_str = ""
    bound = format_gpu_bottleneck(str(line_info.get("gpu_bottleneck", "") or ""))
    return kernel_ms, bw, flops, ai_str, bound


def profile_has_cupti_gpu_data(gpu_kernel_time: Mapping[Any, Mapping[Any, float]]) -> bool:
    """Return True if any line has nonzero CUPTI kernel time."""
    for line_map in gpu_kernel_time.values():
        for value in line_map.values():
            if value > 0.0:
                return True
    return False


def profile_has_cupti_pm_data(
    gpu_counter_kernel_count: Mapping[Any, Mapping[Any, Mapping[str, float]]],
) -> bool:
    """Return True if any line received PM Sampling counter data."""
    for line_map in gpu_counter_kernel_count.values():
        for metric_map in line_map.values():
            if any(value > 0.0 for value in metric_map.values()):
                return True
    return False


# JSON profile metadata for CUPTI PM tiers (v1: sampled/off; v1.5: multipass).
GPU_PM_MODE_OFF = "off"
GPU_PM_MODE_SAMPLED = "sampled"
GPU_PM_MODE_MULTIPASS = "multipass"
GPU_PM_MODE_RANGE = "range"
GPU_COUNTER_PRECISION_SAMPLED = "sampled"
GPU_COUNTER_PRECISION_EXACT = "exact"


def resolve_gpu_pm_mode(
    *,
    gpu_pm_enabled: bool,
    gpu_pm_multipass: bool = False,
    gpu_pm_precise: bool = False,
) -> str:
    """Top-level JSON ``gpu_pm_mode`` when CUPTI is active."""
    if not gpu_pm_enabled:
        return GPU_PM_MODE_OFF
    if gpu_pm_precise:
        return GPU_PM_MODE_RANGE
    if gpu_pm_multipass:
        return GPU_PM_MODE_MULTIPASS
    return GPU_PM_MODE_SAMPLED


def line_gpu_counter_precision(
    *,
    kernel_sec: float,
    has_pm_data: bool,
    gpu_pm_mode: str = "",
    ai_source: str = "",
) -> str:
    """Per-line JSON ``gpu_counter_precision``.

    In range mode, only targeted lines receive merged range counters; mark those
    ``exact`` even when AI comes from ``inst_instruction_proxy`` (byte+inst exact,
    not sass FLOP/byte).
    """
    if kernel_sec <= 0.0 and not has_pm_data:
        return ""
    if gpu_pm_mode == GPU_PM_MODE_RANGE and has_pm_data:
        return GPU_COUNTER_PRECISION_EXACT
    return GPU_COUNTER_PRECISION_SAMPLED
