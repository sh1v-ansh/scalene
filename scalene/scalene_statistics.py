from __future__ import annotations

import os
import pathlib
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import total_ordering
from typing import (
    Any,
    Callable,
    List,
    Mapping,
    NewType,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
)

import cloudpickle
from pydantic import PositiveInt

from scalene.hyperloglog import HyperLogLog
from scalene.runningstats import RunningStats
from scalene.scalene_config import (
    CPU_SAMPLES_RESERVOIR_SIZE,
    MEMORY_FOOTPRINT_RESERVOIR_SIZE,
)
from scalene.sorted_reservoir import sorted_reservoir

Address = NewType("Address", str)
Filename = NewType("Filename", str)
LineNumber = NewType("LineNumber", PositiveInt)
ByteCodeIndex = NewType("ByteCodeIndex", int)
T = TypeVar("T")


def normalize_gpu_stat_filename(path: str) -> str:
    """Canonical path for GPU per-line stats (Activity + range must share keys)."""
    if not path or path == "<unknown>":
        return path
    if not os.path.isabs(path):
        return path
    resolved = os.path.realpath(path)
    if os.name == "nt":
        resolved = os.path.normcase(resolved)
    return resolved


def gpu_stat_filename(path: Any) -> Filename:
    """Filename key for CUPTI per-line aggregates (always normalized)."""
    return Filename(normalize_gpu_stat_filename(str(path)))


@dataclass(frozen=True)
class PyFrameKey:
    """A Python frame in a stitched stack, as captured at sample time.

    Frozen so instances are hashable and usable as parts of dict keys
    (specifically inside CombinedStackKey tuples used to key
    ``ScaleneStatistics.combined_stacks``).

    __slots__ keeps each instance at ~200 bytes instead of ~650 bytes
    (no per-instance __dict__). At the scale of the stitched-stacks
    timeline this is the single biggest in-process memory win. Manual
    slots tuple rather than ``slots=True`` because Scalene supports
    Python 3.8.
    """

    __slots__ = ("filename", "function", "line")
    filename: str
    function: str
    line: int

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Default pickle round-trips frozen+__slots__ dataclasses through
        # __setstate__, which uses __setattr__ — and that is exactly what
        # frozen forbids. Reconstruct via __init__ instead so multiprocess
        # merging (ScaleneStatistics.merge_stats) can unpickle these keys.
        return (self.__class__, (self.filename, self.function, self.line))


@dataclass(frozen=True)
class NativeFrameKey:
    """A native (C/C++) frame in a stitched stack, captured as a raw
    instruction pointer. Symbol resolution happens at report time, not
    in the signal handler. Frozen for the same reason as PyFrameKey.
    """

    __slots__ = ("ip",)
    ip: int

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # See PyFrameKey.__reduce__ — same reason.
        return (self.__class__, (self.ip,))


# A single frame in a stitched stack — either a Python frame or a native
# frame. Discriminate with isinstance(frame, PyFrameKey) /
# isinstance(frame, NativeFrameKey) at use sites.
CombinedFrameKey = Union[PyFrameKey, NativeFrameKey]
# A complete stitched stack, outermost-first.
CombinedStackKey = Tuple[CombinedFrameKey, ...]


@dataclass
class CombinedStackRun:
    """One run-length-encoded entry in the stitched-stacks timeline.

    A "run" is a contiguous sequence of CPU samples that all hit the same
    stitched stack. Storing samples this way collapses tight loops (which
    fire the same stack thousands of times in a row) into a single entry,
    so the timeline can cover arbitrarily long profiling sessions without
    truncation.

    Attributes:
        timestamp: Wallclock seconds at which the first sample of the run
            was taken. Reported as-is; the JSON serializer normalizes
            against the first run's timestamp before emitting.
        stack_key: The stitched stack — same shape as the keys of
            ``ScaleneStatistics.combined_stacks``.
        count: Number of consecutive CPU samples in this run.
        thread_id: Python thread ID (from threading.get_ident()) for the
            thread that generated this sample. None for legacy data or
            when thread info is unavailable. Used by the GUI to color-code
            timeline entries and support per-thread views.

    Non-frozen so ``count`` can be incremented in place when the next
    sample hits the same stack. __slots__ drops the per-run overhead
    from ~590 bytes to ~150 bytes, which matters because the timeline
    can hold up to ``combined_stacks_timeline_max_runs`` (100K) entries.
    """

    __slots__ = ("timestamp", "stack_key", "count", "thread_id")
    timestamp: float
    stack_key: CombinedStackKey
    count: int
    thread_id: int | None  # Python thread ID, None for main/unknown


@dataclass(frozen=True)
class PerThreadNativeStack:
    """A native stack captured from a worker thread via per-thread sampling.

    The per-thread sampler sends SIGPROF to registered worker threads and
    captures their native stacks into a ring buffer. This dataclass wraps
    each captured sample with its thread ID for correlation with Python
    frames.

    Attributes:
        thread_id: Native thread ID (e.g., from gettid on Linux, pthread_mach_thread_np on macOS).
        stack: Tuple of instruction pointers, leaf-first (innermost frame first).
    """

    __slots__ = ("thread_id", "stack")
    thread_id: int
    stack: tuple[int, ...]

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # See PyFrameKey.__reduce__ — same reason.
        return (self.__class__, (self.thread_id, self.stack))


class ProfilingSample:
    def __init__(
        self,
        action: str,
        alloc_time: int,
        count: float,
        python_fraction: float,
        pointer: Address,
        filename: Filename,
        lineno: LineNumber,
        bytecode_index: ByteCodeIndex,
        stack: tuple[StackFrame, ...] | None = None,
    ) -> None:
        self.action = action
        self.alloc_time = alloc_time
        self.count = count
        self.python_fraction = python_fraction
        self.pointer = pointer
        self.filename = filename
        self.lineno = lineno
        self.bytecode_index = bytecode_index
        # Python call stack captured synchronously at allocation time by
        # whereInPythonWithStack (leaf-first); None when the native side
        # predates sync-stack capture or stacks weren't requested.
        self.stack = stack


@total_ordering
class MemcpyProfilingSample:
    def __init__(
        self,
        memcpy_time: int,
        count: float,
        filename: Filename,
        lineno: LineNumber,
        bytecode_index: ByteCodeIndex,
    ) -> None:
        self.memcpy_time = memcpy_time
        self.count = count
        self.filename = filename
        self.lineno = lineno
        self.bytecode_index = bytecode_index

    def __lt__(self, other: MemcpyProfilingSample) -> bool:
        """Compare based on memcpy_time for sorting."""
        return self.memcpy_time < other.memcpy_time

    def __eq__(self, other: object) -> bool:
        """Compare equality based on all fields."""
        if not isinstance(other, MemcpyProfilingSample):
            return NotImplemented
        return (
            self.memcpy_time == other.memcpy_time
            and self.count == other.count
            and self.filename == other.filename
            and self.lineno == other.lineno
            and self.bytecode_index == other.bytecode_index
        )


class StackFrame:
    """Represents a single frame in the stack.

    __slots__ drops each instance from ~660 bytes to ~80 bytes by
    eliminating the per-instance __dict__. StackFrame is the element
    type of ``ScaleneStatistics.memory_stacks`` keys, where every
    malloc sample that flows through ``process_malloc_free_samples``
    constructs fresh frames before the dict dedupes by equality.
    """

    __slots__ = ("filename", "function_name", "line_number")

    def __init__(self, filename: str, function_name: str, line_number: int) -> None:
        self.filename = filename
        self.function_name = function_name
        self.line_number = line_number

    def __repr__(self) -> str:
        return f"{self.filename} {self.function_name}:{self.line_number};"

    def __hash__(self) -> int:
        return hash((self.filename, self.function_name, self.line_number))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, StackFrame):
            return False
        return (
            self.filename == other.filename
            and self.function_name == other.function_name
            and self.line_number == other.line_number
        )


class StackStats:
    """Represents statistics for a stack."""

    __slots__ = ("count", "python_time", "c_time", "cpu_samples")

    def __init__(
        self, count: int, python_time: float, c_time: float, cpu_samples: float
    ) -> None:
        self.count = count
        self.python_time = python_time
        self.c_time = c_time
        self.cpu_samples = cpu_samples

    def __repr__(self) -> str:
        return f" {self.count}"


class CPUStatistics:
    """Statistics related to CPU usage."""

    def __init__(self) -> None:
        # CPU samples for each location in the program spent in the interpreter
        self.cpu_samples_python: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # CPU samples for each location in the program spent in C / libraries / system calls
        self.cpu_samples_c: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Running stats for the fraction of time running on the CPU
        self.cpu_utilization: dict[Any, dict[Any, RunningStats]] = defaultdict(
            lambda: defaultdict(RunningStats)
        )

        # Running stats for core utilization
        self.core_utilization: dict[Any, dict[Any, RunningStats]] = defaultdict(
            lambda: defaultdict(RunningStats)
        )

        # Running count of total CPU samples per file. Used to prune reporting
        self.cpu_samples: dict[Any, float] = defaultdict(float)

        # How many CPU samples have been collected
        self.total_cpu_samples: float = 0.0

        self.cpu_samples_list: dict[Any, dict[Any, sorted_reservoir]] = defaultdict(
            lambda: defaultdict(
                lambda: sorted_reservoir(CPU_SAMPLES_RESERVOIR_SIZE, key=lambda x: x)
            )
        )

        # PyTorch operation time per location (in seconds), attributed via torch.profiler
        # See https://github.com/plasma-umass/scalene/issues/908
        self.torch_cpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # PyTorch GPU/CUDA time per location (in seconds), attributed via torch.profiler
        # Only populated when CUDA is available
        self.torch_gpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # JAX operation time per location (in seconds), attributed via jax.profiler
        self.jax_cpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # JAX GPU time per location (in seconds)
        self.jax_gpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # TensorFlow operation time per location (in seconds), attributed via tf.profiler
        self.tensorflow_cpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # TensorFlow GPU time per location (in seconds)
        self.tensorflow_gpu_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

    def clear(self) -> None:
        """Reset all CPU statistics."""
        self.cpu_samples_python.clear()
        self.cpu_samples_c.clear()
        self.cpu_samples_list.clear()
        self.cpu_utilization.clear()
        self.core_utilization.clear()
        self.cpu_samples.clear()
        self.total_cpu_samples = 0.0
        self.torch_cpu_time.clear()
        self.torch_gpu_time.clear()
        self.jax_cpu_time.clear()
        self.jax_gpu_time.clear()
        self.tensorflow_cpu_time.clear()
        self.tensorflow_gpu_time.clear()


class MemoryStatistics:
    """Statistics related to memory usage."""

    def __init__(self) -> None:
        # Total allocation samples taken
        self.alloc_samples: int = 0

        # Running count of malloc samples per file. Used to prune reporting
        self.malloc_samples: dict[Any, float] = defaultdict(float)

        # malloc samples for each location in the program
        self.memory_malloc_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # number of times samples were added for the above
        self.memory_malloc_count: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # the current footprint for this line
        self.memory_current_footprint: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # the max footprint for this line
        self.memory_max_footprint: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # the current high watermark for this line
        self.memory_current_highwater_mark: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # the aggregate footprint for this line (sum of all final "current"s)
        self.memory_aggregate_footprint: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # the last malloc to trigger a sample (used for leak detection)
        self.last_malloc_triggered = (Filename(""), LineNumber(0), Address("0x0"))

        # mallocs attributable to Python, for each location in the program
        self.memory_python_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # free samples for each location in the program
        self.memory_free_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # number of times samples were added for the above
        self.memory_free_count: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # memcpy samples for each location in the program
        self.memcpy_samples: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # leak score tracking
        self.leak_score: dict[Any, dict[Any, tuple[int, int]]] = defaultdict(
            lambda: defaultdict(lambda: ((0, 0)))
        )

        self.allocation_velocity: tuple[float, float] = (0.0, 0.0)

        # Total memory samples
        self.total_memory_malloc_samples: float = 0.0
        self.total_memory_free_samples: float = 0.0

        # Memory footprint
        self.current_footprint: float = 0.0
        self.max_footprint: float = 0.0
        self.max_footprint_python_fraction: float = 0
        self.max_footprint_loc: tuple[Filename, LineNumber] | None = None

        # Memory footprint samples (time, footprint), bounded via reservoir sampling
        self.memory_footprint_samples: sorted_reservoir = sorted_reservoir(
            MEMORY_FOOTPRINT_RESERVOIR_SIZE, key=lambda x: x[0]
        )

        # Same, but per line
        self.per_line_footprint_samples: dict[Any, dict[Any, sorted_reservoir]] = (
            defaultdict(
                lambda: defaultdict(
                    lambda: sorted_reservoir(
                        MEMORY_FOOTPRINT_RESERVOIR_SIZE, key=lambda x: x[0]
                    )
                )
            )
        )

    def clear(self) -> None:
        """Reset all memory statistics except for memory footprint."""
        self.alloc_samples = 0
        self.malloc_samples.clear()
        self.memory_malloc_samples.clear()
        self.memory_malloc_count.clear()
        self.memory_current_footprint.clear()
        self.memory_max_footprint.clear()
        self.memory_current_highwater_mark.clear()
        self.memory_aggregate_footprint.clear()
        self.memory_python_samples.clear()
        self.memory_free_samples.clear()
        self.memory_free_count.clear()
        self.memcpy_samples.clear()
        self.total_memory_malloc_samples = 0.0
        self.total_memory_free_samples = 0.0
        self.current_footprint = 0.0
        self.leak_score.clear()
        self.last_malloc_triggered = (Filename(""), LineNumber(0), Address("0x0"))
        self.allocation_velocity = (0.0, 0.0)
        self.per_line_footprint_samples.clear()
        # Not clearing current footprint
        # Not clearing max footprint

    def clear_all(self) -> None:
        """Clear all memory statistics."""
        self.clear()
        self.current_footprint = 0
        self.max_footprint = 0
        self.max_footprint_loc = None
        self.per_line_footprint_samples.clear()


# ---------------------------------------------------------------------------
# CUPTI performance counter names
#
# Raw hardware counter names from NVIDIA's PM Sampling API. The native backend
# checks which names the current GPU and CUDA version support; counters that
# are unavailable on a given machine are simply omitted from kernel records.
# ---------------------------------------------------------------------------

# Roofline model inputs: floating-point operations divided by bytes moved.
GPU_COUNTER_DRAM_BYTES = "dram__bytes.sum"
GPU_COUNTER_FP32_OPS = "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum"
GPU_COUNTER_FFMA_OPS = "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"
GPU_COUNTER_INST_EXECUTED_SUM = "sm__inst_executed_realtime.sum"

# PM sampling may store avg/rate inst_executed under their raw metric names;
# only .sum canonical keys are used for counter-based AI.
GPU_COUNTER_INST_EXECUTED_AVG_PREFIX = "sm__inst_executed_realtime.avg"

# If PM op/byte ratio is below this, counters are incompatible scales (common
# when inst_executed PM samples are merged with dram__bytes from another pass).
GPU_AI_MIN_PLAUSIBLE_RATIO = 0.01

# Borrow missing PM throughput metrics from nearby lines (train forward/backward).
GPU_PM_SIBLING_LINE_DISTANCE = 5

# When SM throughput % is unavailable, multipass uses occupancy as a FLOP%
# proxy. Occupancy measures active warps, not FMA throughput; on memory-
# saturated kernels it overstates compute vs DRAM throughput for roofline AI.
# Calibrated on mem-bound GEMM (cupti_bench.py); override via env for other
# workload shapes (see CUPTI-GPU-Development.md §P1).
def _parse_occupancy_scale() -> float:
    raw = os.environ.get("SCALENE_GPU_OCCUPANCY_SCALE", "0.386")
    try:
        val = float(raw)
        return val if val > 0.0 else 0.386
    except ValueError:
        return 0.386


GPU_OCCUPANCY_TO_COMPUTE_UTIL = _parse_occupancy_scale()


def counter_is_rate_metric(metric: str) -> bool:
    """True for PM throughput / occupancy / ratio counters (average, not sum)."""
    return ".pct" in metric or ".ratio" in metric or ".avg." in metric

# Utilization and throughput metrics used when classifying bottlenecks.
GPU_COUNTER_SM_CYCLES = "sm__cycles_active.sum"
GPU_COUNTER_ACHIEVED_OCCUPANCY = "sm__warps_active.avg.pct_of_peak_sustained_active"
GPU_COUNTER_L2_HIT_RATE = "lts__t_sector_hit_rate.pct"
GPU_COUNTER_DRAM_BW_PCT = "dram__throughput.avg.pct_of_peak_sustained_active"
GPU_COUNTER_DRAM_BW_PCT_ELAPSED = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
)
# Active-only DRAM % often saturates near 100% on short kernels; not Nsight SOL elapsed.
GPU_DRAM_BW_ACTIVE_SATURATION = 95.0
# Below this DRAM throughput %, utilization-roofline AI ratios are not meaningful.
GPU_ROOFLINE_MIN_BW_PCT = 5.0
# Reject utilization-roofline AI above this (guards divide-by-tiny-BW blowups).
GPU_ROOFLINE_MAX_AI = 500.0
# Kernels per bench iter above this ⇒ multi-kernel forward line (not GEMM hybrid).
GPU_MULTI_KERNEL_PER_ITER_RATIO = 2.0
GPU_COUNTER_FLOPS_PCT = "sm__throughput.avg.pct_of_peak_sustained_active"
GPU_COUNTER_FLOPS_PCT_ELAPSED = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
GPU_COUNTER_TENSOR_CORE_PCT = (
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
)
# Some newer GPUs (e.g. RTX 50-series) expose this name instead; the native
# backend picks whichever name cuptiPmSamplingGetCounterAvailability reports.
GPU_COUNTER_TENSOR_CORE_PCT_ALT = (
    "sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_active"
)
GPU_COUNTER_SYNC_STALL_RATIO = (
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
)
GPU_COUNTER_ATOMIC_STALL_RATIO = (
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
)

# Kernels whose GPU runtime is below this threshold are treated as launch-
# overhead bound rather than being analyzed with the roofline model.
GPU_SHORT_KERNEL_THRESHOLD_NS = 10_000  # 10 microseconds


class GPUStatistics:
    """Statistics related to GPU usage."""

    def __init__(self) -> None:
        # GPU samples for each location in the program
        self.gpu_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Number of GPU samples taken (actually weighted by elapsed wallclock time)
        self.n_gpu_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # GPU memory samples for each location in the program
        self.gpu_mem_samples: dict[Any, dict[Any, RunningStats]] = defaultdict(
            lambda: defaultdict(RunningStats)
        )

        # How many GPU samples have been collected
        self.total_gpu_samples: float = 0.0

        # Total time, in seconds, that GPU kernels launched from each source
        # line spent running on the GPU. Populated from CUPTI kernel timing
        # records when fine-grained GPU profiling is active.
        self.gpu_kernel_time: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Accumulated PM Sampling counter values per source line. Each inner
        # dict maps a counter name (see GPU_COUNTER_* above) to the running
        # sum of raw values observed for kernels attributed to that line.
        self.gpu_counter_samples: dict[Any, dict[Any, dict[str, float]]] = (
            defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        )

        # Kernels that contributed each PM counter (for averaging; may be
        # fewer than gpu_kernel_count when some drains lack PM data).
        self.gpu_counter_kernel_count: dict[Any, dict[Any, dict[str, float]]] = (
            defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        )

        # How many times cudaDeviceSynchronize (or equivalent) was called from
        # each source line. High counts indicate CPU-GPU synchronization cost.
        self.gpu_sync_count: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Number of very short GPU kernels launched from each source line.
        # Used to flag lines that are bound by kernel launch overhead.
        self.gpu_short_kernel_count: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Total kernels finished and attributed to each source line.
        self.gpu_kernel_count: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.gpu_attribution_sources: dict[Any, dict[Any, dict[str, float]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(float))
        )
        self.collection_diagnostics: dict[str, int] = {}

        # Merged Activity timestamp window per line for line-level PM aggregation
        # (min kernel start, max kernel end across all kernels on that line).
        self.gpu_line_window_start_ns: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.gpu_line_window_end_ns: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Peak FP32 throughput (FLOP/s) for roofline AI when sass op counters
        # are unavailable in PM sampling (common on Ada/RTX 40xx).
        self.peak_fp32_flops_per_sec: float = 0.0
        # Peak DRAM bandwidth (GB/s) for roofline ridge and BW% fallback.
        self.peak_dram_gbps: float = 0.0

        # Per-launch kernel catalog (name, grid, block) for hybrid static AI.
        self.gpu_kernel_launches: dict[Any, dict[Any, list[Any]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Range profiling metadata per line (exact counters, replay counts).
        self.gpu_line_range_exact: dict[Any, dict[Any, bool]] = defaultdict(
            lambda: defaultdict(bool)
        )
        self.gpu_range_bytes_replay_count: dict[Any, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )

    def clear(self) -> None:
        """Reset all GPU statistics."""
        self.gpu_samples.clear()
        self.n_gpu_samples.clear()
        self.gpu_mem_samples.clear()
        self.total_gpu_samples = 0.0
        self.gpu_kernel_time.clear()
        self.gpu_counter_samples.clear()
        self.gpu_counter_kernel_count.clear()
        self.gpu_sync_count.clear()
        self.gpu_short_kernel_count.clear()
        self.gpu_kernel_count.clear()
        self.gpu_attribution_sources.clear()
        self.collection_diagnostics.clear()
        self.gpu_line_window_start_ns.clear()
        self.gpu_line_window_end_ns.clear()
        self.gpu_kernel_launches.clear()
        self.gpu_line_range_exact.clear()
        self.gpu_range_bytes_replay_count.clear()

    def _prefer_elapsed_pm(self, filename: Any, lineno: Any) -> bool:
        """Range exact lines prefer elapsed throughput % (matches Nsight SOL)."""
        return bool(self.gpu_line_range_exact[filename][lineno])

    def average_counter(self, filename: Any, lineno: Any, metric: str) -> float:
        """Return the mean accumulated value for one PM counter on a line."""
        count = self.gpu_counter_kernel_count[filename][lineno].get(metric, 0.0)
        if count <= 0.0:
            return 0.0
        return self.gpu_counter_samples[filename][lineno].get(metric, 0.0) / count

    def total_counter(self, filename: Any, lineno: Any, metric: str) -> float:
        """Return the accumulated (summed) value for one PM counter on a line."""
        return self.gpu_counter_samples[filename][lineno].get(metric, 0.0)

    def _range_replay_count(self, filename: Any, lineno: Any) -> int:
        """Range replay samples for byte counter aggregation on this line."""
        from scalene.scalene_gpu_sass_flops import _infer_bytes_replay_count

        stored = self.gpu_range_bytes_replay_count[filename][lineno]
        if stored > 0:
            return stored
        cumulative = self.total_counter(filename, lineno, GPU_COUNTER_DRAM_BYTES)
        return _infer_bytes_replay_count(cumulative, 0)

    def _activity_kernel_count(self, filename: Any, lineno: Any) -> float:
        """Activity-attributed launch count (fallbacks when the counter is missing)."""
        count = self.gpu_kernel_count[filename][lineno]
        if count > 0.0:
            return count
        launches = self.gpu_kernel_launches[filename][lineno]
        if launches:
            return float(len(launches))
        bench_iters = os.environ.get("SCALENE_GPU_BENCH_ITERS", "")
        if bench_iters:
            try:
                parsed = float(int(bench_iters))
                if parsed > 0.0:
                    return parsed
            except ValueError:
                pass
        return 0.0

    def _bench_iteration_count(self) -> int:
        """Optional iteration count from ``SCALENE_GPU_BENCH_ITERS``."""
        raw = os.environ.get("SCALENE_GPU_BENCH_ITERS", "").strip()
        if not raw:
            return 0
        try:
            parsed = int(raw)
            return parsed if parsed > 0 else 0
        except ValueError:
            return 0

    def line_hybrid_pm_bytes_eligible(self, filename: Any, lineno: Any) -> bool:
        """True when PM throughput may estimate per-replay bytes (dense GEMM bench lines)."""
        from scalene.scalene_gpu_sass_flops import (
            _gemm_problem_size,
            launches_include_gemm,
        )

        if _gemm_problem_size() is None:
            return False
        launches = self.gpu_kernel_launches[filename][lineno]
        if not launches_include_gemm(launches):
            return False
        bench_iters = self._bench_iteration_count()
        kernel_count = self.gpu_kernel_count[filename][lineno]
        if bench_iters > 0 and kernel_count > bench_iters * GPU_MULTI_KERNEL_PER_ITER_RATIO:
            return False
        if len(launches) > 0:
            unique_names = {launch.name for launch in launches}
            if len(unique_names) > 2:
                return False
        return True

    def line_is_multi_kernel_forward(self, filename: Any, lineno: Any) -> bool:
        """True when the line aggregates many distinct kernels (CNN/transformer forwards)."""
        if self.line_hybrid_pm_bytes_eligible(filename, lineno):
            return False
        launches = self.gpu_kernel_launches[filename][lineno]
        if launches:
            unique_names = {launch.name for launch in launches}
            if len(unique_names) > 2:
                return True
        bench_iters = self._bench_iteration_count()
        kernel_count = self.gpu_kernel_count[filename][lineno]
        if bench_iters > 0:
            if kernel_count > float(bench_iters) * GPU_MULTI_KERNEL_PER_ITER_RATIO:
                return True
        if self.gpu_line_range_exact[filename][lineno]:
            replays = self._range_replay_count(filename, lineno)
            if replays > 10 and kernel_count > replays * GPU_MULTI_KERNEL_PER_ITER_RATIO:
                return True
        return False

    def _range_per_launch_kernel_sec(self, filename: Any, lineno: Any) -> float:
        kernel_sec = self.gpu_kernel_time[filename][lineno]
        if kernel_sec <= 0.0:
            return 0.0
        if self.gpu_line_range_exact[filename][lineno]:
            bench_iters = self._bench_iteration_count()
            if bench_iters > 0:
                return kernel_sec / float(bench_iters)
            count = self._activity_kernel_count(filename, lineno)
            if count > 0.0:
                return kernel_sec / count
            replays = self._range_replay_count(filename, lineno)
            if replays > 0:
                return kernel_sec / float(replays)
        count = self._activity_kernel_count(filename, lineno)
        if count > 0.0:
            return kernel_sec / count
        launches = self.gpu_kernel_launches[filename][lineno]
        if launches:
            mean_ns = sum(rec.duration_ns for rec in launches) / float(len(launches))
            if mean_ns > 0:
                return mean_ns / 1e9
        return 0.0

    def bytes_replay_count(self, filename: Any, lineno: Any) -> int:
        """Replay count for dividing cumulative DRAM bytes into per-replay values."""
        stored = self.gpu_range_bytes_replay_count[filename][lineno]
        if stored > 0:
            return stored
        from scalene.scalene_gpu_sass_flops import launches_include_gemm

        launches = self.gpu_kernel_launches[filename][lineno]
        bench_iters = self._bench_iteration_count()
        if launches_include_gemm(launches) and bench_iters > 0:
            return bench_iters
        kernel_count = int(self.gpu_kernel_count[filename][lineno])
        if kernel_count > 0:
            return kernel_count
        if bench_iters > 0:
            return bench_iters
        if launches:
            return len(launches)
        return 0

    def _dram_throughput_pct_for_byte_estimation(
        self, filename: Any, lineno: Any
    ) -> float:
        """PM DRAM throughput % suitable for byte estimation (no bytes/time fallback)."""
        pct_el = self.average_counter(
            filename, lineno, GPU_COUNTER_DRAM_BW_PCT_ELAPSED
        )
        if pct_el > 0.0:
            return min(100.0, pct_el)
        pct = self.average_counter(filename, lineno, GPU_COUNTER_DRAM_BW_PCT)
        if pct <= 0.0 or pct != pct:
            return 0.0
        if pct >= GPU_DRAM_BW_ACTIVE_SATURATION and pct_el <= 0.0:
            return 0.0
        return min(100.0, pct)

    def estimate_dram_bytes_from_pm(
        self, filename: Any, lineno: Any, peak_gbps: float
    ) -> Tuple[float, bool]:
        """Estimate cumulative DRAM bytes from PM throughput when byte counter is missing."""
        measured = self.total_counter(filename, lineno, GPU_COUNTER_DRAM_BYTES)
        if measured > 0.0:
            return measured, False
        if not self.line_hybrid_pm_bytes_eligible(filename, lineno):
            return 0.0, False
        kernel_sec = self.gpu_kernel_time[filename][lineno]
        peak = self._peak_dram_gbps(peak_gbps)
        bw_pct = self._dram_throughput_pct_for_byte_estimation(filename, lineno)
        if kernel_sec <= 0.0 or peak <= 0.0 or bw_pct <= 0.0:
            return 0.0, False
        achieved_gbps = (bw_pct / 100.0) * peak
        return achieved_gbps * 1e9 * kernel_sec, True

    def effective_dram_bytes_detail(
        self, filename: Any, lineno: Any, peak_gbps: float
    ) -> Tuple[float, float, int, bool]:
        """Return (cumulative_bytes, per_replay_bytes, replay_count, estimated)."""
        cumulative, estimated = self.estimate_dram_bytes_from_pm(
            filename, lineno, peak_gbps
        )
        replays = self.bytes_replay_count(filename, lineno)
        if cumulative <= 0.0:
            return 0.0, 0.0, replays, estimated
        per_replay = cumulative / float(replays) if replays > 0 else cumulative
        return cumulative, per_replay, replays, estimated

    def _range_per_replay_bytes(self, filename: Any, lineno: Any) -> float:
        cumulative = self.total_counter(filename, lineno, GPU_COUNTER_DRAM_BYTES)
        replays = self._range_replay_count(filename, lineno)
        if cumulative <= 0.0 or replays <= 0:
            return 0.0
        return cumulative / float(replays)

    def _peak_dram_gbps(self, peak_gbps: float) -> float:
        if peak_gbps > 0.0:
            return peak_gbps
        return self.peak_dram_gbps

    def _range_achieved_dram_pct(
        self, filename: Any, lineno: Any, peak_gbps: float
    ) -> float:
        """DRAM % from range per-replay bytes and per-launch kernel time."""
        peak_gbps = self._peak_dram_gbps(peak_gbps)
        if peak_gbps <= 0.0:
            return 0.0
        per_replay_bytes = self._range_per_replay_bytes(filename, lineno)
        per_launch_sec = self._range_per_launch_kernel_sec(filename, lineno)
        if per_replay_bytes <= 0.0 or per_launch_sec <= 0.0:
            return 0.0
        achieved_gbps = (per_replay_bytes / 1e9) / per_launch_sec
        return min(100.0, 100.0 * achieved_gbps / peak_gbps)

    def _range_estimated_sm_pct_from_gemm(self, filename: Any, lineno: Any) -> float:
        """Estimate SM throughput % when Ada range replay lacks SM elapsed PM."""
        from scalene.scalene_gpu_sass_flops import (
            _gemm_problem_size,
            launches_include_gemm,
        )

        gemm_n = _gemm_problem_size()
        if gemm_n is None:
            return 0.0
        launches = self.gpu_kernel_launches[filename][lineno]
        if launches and not launches_include_gemm(launches):
            return 0.0
        per_launch_sec = self._range_per_launch_kernel_sec(filename, lineno)
        peak = self.peak_fp32_flops_per_sec
        if per_launch_sec <= 0.0 or peak <= 0.0:
            return 0.0
        achieved = (2.0 * float(gemm_n) ** 3) / per_launch_sec
        return min(100.0, 100.0 * achieved / peak)

    def effective_dram_bw_pct(
        self,
        filename: Any,
        lineno: Any,
        peak_gbps: float,
        *,
        for_roofline: bool = False,
    ) -> float:
        """DRAM bandwidth % comparable to Nsight SOL elapsed when possible.

        PM ``pct_of_peak_sustained_active`` often reads ~100% on short kernels and
        is not comparable to Nsight ``pct_of_peak_sustained_elapsed``. When only
        active is available, export blank (0) unless ``for_roofline`` is set for
        internal roofline AI estimation.
        """
        if (
            not for_roofline
            and self.line_is_multi_kernel_forward(filename, lineno)
        ):
            return 0.0
        peak_gbps = self._peak_dram_gbps(peak_gbps)
        cumulative_bytes = self.total_counter(filename, lineno, GPU_COUNTER_DRAM_BYTES)
        range_exact = self.gpu_line_range_exact[filename][lineno]
        range_pct = 0.0
        if cumulative_bytes > 0.0:
            range_pct = self._range_achieved_dram_pct(filename, lineno, peak_gbps)
            if range_pct >= 1.0 or (range_exact and range_pct > 0.0):
                return range_pct
        pct_el = self.average_counter(
            filename, lineno, GPU_COUNTER_DRAM_BW_PCT_ELAPSED
        )
        if pct_el >= 1.0:
            if range_exact and cumulative_bytes > 0.0 and range_pct > 0.0:
                return range_pct
            if (
                range_exact
                and cumulative_bytes > 0.0
                and pct_el >= GPU_DRAM_BW_ACTIVE_SATURATION
            ):
                return 0.0
            return min(100.0, pct_el)
        pct = self.average_counter(filename, lineno, GPU_COUNTER_DRAM_BW_PCT)
        if pct != pct or pct == float("inf") or pct == float("-inf"):  # NaN/inf
            pct = 0.0
        if pct >= 1.0:
            if (
                not for_roofline
                and pct >= GPU_DRAM_BW_ACTIVE_SATURATION
                and pct_el < 1.0
            ):
                return 0.0
            if (
                not for_roofline
                and pct_el < 1.0
                and self.line_is_multi_kernel_forward(filename, lineno)
            ):
                return 0.0
            return min(100.0, pct)
        if cumulative_bytes > 0.0:
            range_pct = self._range_achieved_dram_pct(
                filename, lineno, peak_gbps
            )
            if range_pct > 0.0:
                return range_pct
        bytes_moved = cumulative_bytes
        kernel_sec = self.gpu_kernel_time[filename][lineno]
        if bytes_moved <= 0.0 or kernel_sec <= 0.0 or peak_gbps <= 0.0:
            return pct
        per_launch_sec = self._range_per_launch_kernel_sec(filename, lineno)
        if per_launch_sec > 0.0 and self._range_replay_count(filename, lineno) > 0:
            per_replay_bytes = self._range_per_replay_bytes(filename, lineno)
            if per_replay_bytes > 0.0:
                achieved_gbps = (per_replay_bytes / 1e9) / per_launch_sec
                return min(100.0, 100.0 * achieved_gbps / peak_gbps)
        achieved_gbps = (bytes_moved / 1e9) / kernel_sec
        return min(100.0, 100.0 * achieved_gbps / peak_gbps)

    def effective_flops_pct(self, filename: Any, lineno: Any) -> float:
        """SM/compute throughput % from PM counter, with Ada fallbacks."""
        pct, _proxy = self.effective_flops_pct_detail(filename, lineno)
        return pct

    def effective_flops_pct_detail(
        self, filename: Any, lineno: Any
    ) -> Tuple[float, bool]:
        """Return (compute throughput %, True when value is occupancy proxy)."""
        if self._prefer_elapsed_pm(filename, lineno):
            pct_el = self.average_counter(
                filename, lineno, GPU_COUNTER_FLOPS_PCT_ELAPSED
            )
            if pct_el > 0.0:
                return min(100.0, pct_el), False
        pct = self.average_counter(filename, lineno, GPU_COUNTER_FLOPS_PCT)
        if pct > 0.0:
            return min(100.0, pct), False
        pct_el = self.average_counter(filename, lineno, GPU_COUNTER_FLOPS_PCT_ELAPSED)
        if pct_el > 0.0:
            return min(100.0, pct_el), False
        # Multipass on Ada may only collect warps-active when SM throughput fails.
        occ = self.average_counter(filename, lineno, GPU_COUNTER_ACHIEVED_OCCUPANCY)
        if occ > 0.0:
            return min(100.0, occ), True
        if self._prefer_elapsed_pm(filename, lineno):
            est = self._range_estimated_sm_pct_from_gemm(filename, lineno)
            if est > 0.0:
                return est, True
        return 0.0, False

    def effective_tensor_core_pct(self, filename: Any, lineno: Any) -> float:
        """Tensor-core throughput % from PM counters (separate from SM FLOP%)."""
        for alt in (GPU_COUNTER_TENSOR_CORE_PCT, GPU_COUNTER_TENSOR_CORE_PCT_ALT):
            alt_pct = self.average_counter(filename, lineno, alt)
            if alt_pct > 0.0:
                return min(100.0, alt_pct)
        return 0.0

    def tensor_core_underutilized(self, filename: Any, lineno: Any) -> bool:
        """True when tensor-core throughput is low relative to compute activity."""
        from scalene.scalene_gpu_bottleneck import (
            TENSOR_CORE_LOW_PCT,
            TENSOR_CORE_UNDERUTIL_SM_MIN_PCT,
        )

        tc = self.effective_tensor_core_pct(filename, lineno)
        if tc <= 0.0:
            return False
        if tc >= TENSOR_CORE_LOW_PCT:
            return False
        sm, is_proxy = self.effective_flops_pct_detail(filename, lineno)
        if self.line_is_multi_kernel_forward(filename, lineno):
            return True
        if is_proxy:
            return sm >= TENSOR_CORE_UNDERUTIL_SM_MIN_PCT
        if sm < TENSOR_CORE_UNDERUTIL_SM_MIN_PCT:
            return False
        return tc < sm * 0.5

    def classify_bottleneck(self, filename: Any, lineno: Any) -> str:
        """Classify the dominant GPU bottleneck at a source line."""
        from scalene.scalene_gpu_bottleneck import (
            GPU_AI_SOURCE_COUNTERS,
            GPU_AI_SOURCE_INST_PROXY,
            GPU_AI_SOURCE_ROOFLINE,
            ai_source_is_trusted_for_roofline,
            classify_gpu_bottleneck,
            compute_ridge_point,
        )

        raw = self.gpu_counter_samples[filename][lineno]
        counts = self.gpu_counter_kernel_count[filename][lineno]
        activity_kernels = self.gpu_kernel_count[filename][lineno]
        kernel_time_sec = self.gpu_kernel_time[filename][lineno]
        _ai, ai_source = self.arithmetic_intensity_detail(filename, lineno)
        ai_is_estimated = not ai_source_is_trusted_for_roofline(ai_source)
        # Per-metric kernel counts differ after line-level PM aggregation (count=1
        # for merged window values). Pass pre-averaged counters for PM metrics;
        # keep the real kernel count for sync/launch heuristics.
        averaged = {
            metric: raw[metric] / counts[metric]
            for metric in raw
            if counts.get(metric, 0) > 0
        }
        ridge = compute_ridge_point(
            self.peak_fp32_flops_per_sec, self.peak_dram_gbps
        )
        if averaged:
            return classify_gpu_bottleneck(
                sync_count=self.gpu_sync_count[filename][lineno],
                kernel_count=activity_kernels,
                short_kernel_count=self.gpu_short_kernel_count[filename][lineno],
                kernel_time_sec=kernel_time_sec,
                arithmetic_intensity=_ai,
                counters=averaged,
                ridge_point=ridge,
                counters_are_averaged=True,
                ai_is_estimated=ai_is_estimated,
            )
        return classify_gpu_bottleneck(
            sync_count=self.gpu_sync_count[filename][lineno],
            kernel_count=activity_kernels,
            short_kernel_count=self.gpu_short_kernel_count[filename][lineno],
            kernel_time_sec=kernel_time_sec,
            arithmetic_intensity=_ai,
            counters=raw,
            ridge_point=ridge,
            counters_are_averaged=False,
            ai_is_estimated=ai_is_estimated,
        )

    def bytes_for_arithmetic_intensity(
        self, filename: Any, lineno: Any, peak_gbps: float = 0.0
    ) -> Tuple[float, bool]:
        """Return (bytes moved, estimated_from_bw_pct)."""
        bytes_moved, estimated = self.estimate_dram_bytes_from_pm(
            filename, lineno, peak_gbps
        )
        if bytes_moved > 0.0:
            return bytes_moved, estimated
        return 0.0, False

    def utilization_roofline_arithmetic_intensity(
        self, filename: Any, lineno: Any
    ) -> float:
        """Estimate FLOP/byte from PM throughput % (standard sampling roofline).

        Uses ridge × (compute_throughput% / dram_throughput%) when both PM
        counters are ``pct_of_peak_sustained_active``. When SM throughput is
        missing, scales occupancy (a warp proxy) before applying the ratio.
        """
        if self.line_is_multi_kernel_forward(filename, lineno):
            return 0.0
        peak_fp32 = self.peak_fp32_flops_per_sec
        peak_dram = self.peak_dram_gbps
        if peak_fp32 <= 0.0 or peak_dram <= 0.0:
            return 0.0
        ridge = peak_fp32 / (peak_dram * 1e9)
        bw_pct = self.effective_dram_bw_pct(
            filename, lineno, peak_dram, for_roofline=True
        )
        if bw_pct < GPU_ROOFLINE_MIN_BW_PCT:
            return 0.0
        compute_pct, is_proxy = self.effective_flops_pct_detail(filename, lineno)
        ai = 0.0
        if compute_pct > 0.0 and not is_proxy:
            ai = ridge * (compute_pct / bw_pct)
        else:
            occ_pct = self.average_counter(
                filename, lineno, GPU_COUNTER_ACHIEVED_OCCUPANCY
            )
            if occ_pct > 0.0 and bw_pct >= 50.0:
                compute_proxy = occ_pct * GPU_OCCUPANCY_TO_COMPUTE_UTIL
                ai = ridge * (compute_proxy / bw_pct)
            else:
                for alt in (
                    GPU_COUNTER_TENSOR_CORE_PCT,
                    GPU_COUNTER_TENSOR_CORE_PCT_ALT,
                ):
                    tensor_pct = self.average_counter(filename, lineno, alt)
                    if tensor_pct > 0.0:
                        ai = ridge * (tensor_pct / bw_pct)
                        break
        if ai <= 0.0 or ai > GPU_ROOFLINE_MAX_AI:
            return 0.0
        return ai

    def arithmetic_intensity(
        self, filename: Any, lineno: Any
    ) -> float:
        """Return FLOPs per byte moved for a source line (roofline x-axis)."""
        ai, _source = self.arithmetic_intensity_detail(filename, lineno)
        return ai

    def _sass_flop_count(self, counters: Mapping[str, float]) -> Tuple[float, float]:
        """Return (sass_flop_count, inst_executed_sum) from PM counters."""
        fp32_ops = counters.get(GPU_COUNTER_FP32_OPS, 0.0)
        ffma_ops = counters.get(GPU_COUNTER_FFMA_OPS, 0.0)
        inst_executed = counters.get(GPU_COUNTER_INST_EXECUTED_SUM, 0.0)
        if ffma_ops > 0.0 and ffma_ops < 1.0e6 and inst_executed > ffma_ops * 1000.0:
            ffma_ops = 0.0
        return fp32_ops + 2.0 * ffma_ops, inst_executed

    def arithmetic_intensity_detail(
        self, filename: Any, lineno: Any
    ) -> Tuple[float, str]:
        """Return (FLOPs/byte, source tag) for a source line.

        Uses PM sass op counters when present; otherwise estimates from achieved
        compute utilization (FLOP%), kernel time, and device peak FP32.
        """
        from scalene.scalene_gpu_bottleneck import (
            GPU_AI_SOURCE_COUNTERS,
            GPU_AI_SOURCE_INST_PROXY,
            GPU_AI_SOURCE_NONE,
            GPU_AI_SOURCE_ROOFLINE,
            GPU_AI_SOURCE_SASS_STATIC,
            counter_ai_diverges_from_roofline,
        )
        from scalene.scalene_gpu_sass_flops import (
            hybrid_ai_enabled,
        )

        counters = self.gpu_counter_samples[filename][lineno]
        peak_dram = self.peak_dram_gbps
        bytes_moved, bytes_estimated = self.bytes_for_arithmetic_intensity(
            filename, lineno, peak_dram
        )

        if hybrid_ai_enabled() and (
            bytes_moved > 0.0 or self.line_hybrid_pm_bytes_eligible(filename, lineno)
        ):
            launches = self.gpu_kernel_launches[filename][lineno]
            replay_count = self.bytes_replay_count(filename, lineno)
            from scalene.scalene_gpu_sass_flops import (
                estimate_gemm_static_ai,
                hybrid_arithmetic_intensity,
            )

            if bytes_moved > 0.0:
                gemm_ai = estimate_gemm_static_ai(
                    launches, bytes_moved, replay_count
                )
                if gemm_ai > 0.0:
                    return gemm_ai, GPU_AI_SOURCE_SASS_STATIC
                if not bytes_estimated:
                    hybrid_ai, _static_flops, _bytes_used = hybrid_arithmetic_intensity(
                        launches, bytes_moved
                    )
                    if hybrid_ai > 0.0:
                        return hybrid_ai, GPU_AI_SOURCE_SASS_STATIC

            elif self.line_hybrid_pm_bytes_eligible(filename, lineno):
                hybrid_ai, _static_flops, _bytes_used = hybrid_arithmetic_intensity(
                    launches, bytes_moved
                )
                if hybrid_ai > 0.0:
                    return hybrid_ai, GPU_AI_SOURCE_SASS_STATIC

        util_ai = 0.0
        if bytes_moved <= 0.0:
            if not self.line_is_multi_kernel_forward(filename, lineno):
                util_ai = self.utilization_roofline_arithmetic_intensity(
                    filename, lineno
                )
                if util_ai > 0.0:
                    return util_ai, GPU_AI_SOURCE_ROOFLINE
            return 0.0, GPU_AI_SOURCE_NONE

        util_ai = self.utilization_roofline_arithmetic_intensity(filename, lineno)
        sass_flops, inst_executed = self._sass_flop_count(counters)

        if sass_flops > 0.0:
            ai = sass_flops / bytes_moved
            if ai >= GPU_AI_MIN_PLAUSIBLE_RATIO:
                if util_ai > 0.0 and counter_ai_diverges_from_roofline(ai, util_ai):
                    return util_ai, GPU_AI_SOURCE_ROOFLINE
                if bytes_estimated:
                    return ai, GPU_AI_SOURCE_ROOFLINE
                return ai, GPU_AI_SOURCE_COUNTERS

        if inst_executed > 0.0:
            if self.line_is_multi_kernel_forward(filename, lineno):
                if util_ai > 0.0:
                    return util_ai, GPU_AI_SOURCE_ROOFLINE
                return 0.0, GPU_AI_SOURCE_NONE
            ai = inst_executed / bytes_moved
            if ai >= GPU_AI_MIN_PLAUSIBLE_RATIO and ai <= GPU_ROOFLINE_MAX_AI:
                if util_ai > 0.0:
                    return util_ai, GPU_AI_SOURCE_ROOFLINE
                return ai, GPU_AI_SOURCE_INST_PROXY

        if util_ai > 0.0:
            return util_ai, GPU_AI_SOURCE_ROOFLINE
        roofline_ai = self.roofline_arithmetic_intensity(
            filename, lineno, bytes_moved
        )
        if roofline_ai > 0.0:
            return roofline_ai, GPU_AI_SOURCE_ROOFLINE
        return 0.0, GPU_AI_SOURCE_NONE

    def roofline_arithmetic_intensity(
        self, filename: Any, lineno: Any, bytes_moved: float
    ) -> float:
        """Estimate FLOPs/byte from PM FLOP% and kernel time when op counters are missing."""
        kernel_sec = self.gpu_kernel_time[filename][lineno]
        peak = self.peak_fp32_flops_per_sec
        if bytes_moved <= 0.0 or kernel_sec <= 0.0 or peak <= 0.0:
            return 0.0
        flop_pct = self.effective_flops_pct(filename, lineno)
        if flop_pct <= 0.0:
            return 0.0
        estimated_flops = (flop_pct / 100.0) * peak * kernel_sec
        if estimated_flops <= 0.0:
            return 0.0
        return estimated_flops / bytes_moved

    def record_kernel(
        self,
        filename: Any,
        lineno: Any,
        duration_ns: int,
        counters: dict[str, float] | None = None,
        start_ns: int = 0,
        end_ns: int = 0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Accumulate one finished GPU kernel attributed to a source line."""
        from scalene.scalene_gpu_sass_flops import GpuKernelLaunchRecord, parse_kernel_meta

        filename = gpu_stat_filename(filename)
        self.gpu_kernel_time[filename][lineno] += duration_ns / 1_000_000_000
        self.gpu_kernel_count[filename][lineno] += 1.0
        source = str((meta or {}).get("attribution_source", "legacy_unknown"))
        self.gpu_attribution_sources[filename][lineno][source] += 1.0
        if duration_ns < GPU_SHORT_KERNEL_THRESHOLD_NS:
            self.gpu_short_kernel_count[filename][lineno] += 1.0
        if meta:
            name, grid, block = parse_kernel_meta(meta)
            if name or any(grid) or any(block):
                dram_bytes = float((counters or {}).get(GPU_COUNTER_DRAM_BYTES, 0.0))
                self.gpu_kernel_launches[filename][lineno].append(
                    GpuKernelLaunchRecord(
                        name=name,
                        grid=grid,
                        block=block,
                        duration_ns=duration_ns,
                        dram_bytes=dram_bytes,
                    )
                )
        if start_ns > 0 and end_ns > start_ns:
            prev_start = self.gpu_line_window_start_ns[filename][lineno]
            if prev_start == 0 or start_ns < prev_start:
                self.gpu_line_window_start_ns[filename][lineno] = start_ns
            prev_end = self.gpu_line_window_end_ns[filename][lineno]
            if end_ns > prev_end:
                self.gpu_line_window_end_ns[filename][lineno] = end_ns
        for metric, value in (counters or {}).items():
            if value != value or value == float("inf") or value == float("-inf"):
                continue
            if metric.endswith(".sum") and value <= 0.0:
                continue
            self.gpu_counter_samples[filename][lineno][metric] += value
            self.gpu_counter_kernel_count[filename][lineno][metric] += 1.0

    def set_line_pm_counters(
        self,
        filename: Any,
        lineno: Any,
        counters: Mapping[str, float],
        *,
        from_range: bool = False,
        range_meta: Mapping[str, Any] | None = None,
    ) -> None:
        """Replace per-kernel PM aggregates with one line-level PM window sample."""
        filename = gpu_stat_filename(filename)
        self.gpu_counter_samples[filename][lineno].clear()
        self.gpu_counter_kernel_count[filename][lineno].clear()
        for metric, value in counters.items():
            if value > 0.0:
                self.gpu_counter_samples[filename][lineno][metric] = value
                self.gpu_counter_kernel_count[filename][lineno][metric] = 1.0
        if from_range:
            self.gpu_line_range_exact[filename][lineno] = True
            bytes_replays = 0
            if range_meta:
                bytes_replays = int(range_meta.get("bytes_replay_count", 0) or 0)
            if bytes_replays <= 0:
                dram_bytes = float(counters.get(GPU_COUNTER_DRAM_BYTES, 0.0))
                if dram_bytes > 0.0:
                    from scalene.scalene_gpu_sass_flops import _infer_bytes_replay_count

                    bytes_replays = _infer_bytes_replay_count(dram_bytes, 0)
            if bytes_replays > 0:
                self.gpu_range_bytes_replay_count[filename][lineno] = bytes_replays

    def apply_line_pm_aggregation(
        self,
        query_pm_window: Callable[[int, int], Mapping[str, float]],
    ) -> None:
        """Re-query PM over merged [min(start), max(end)] per attributed line.

        Line-level query updates metrics it returns; per-kernel PM from each
        sync is kept for other metrics (multi-pass: each pass covers one slot).
        """
        for fname, line_starts in list(self.gpu_line_window_start_ns.items()):
            for lineno, start_ns in line_starts.items():
                end_ns = self.gpu_line_window_end_ns[fname][lineno]
                if start_ns <= 0 or end_ns <= start_ns:
                    continue
                if self.gpu_kernel_time[fname][lineno] <= 0.0:
                    continue
                counters = query_pm_window(start_ns, end_ns)
                if not counters:
                    continue
                for metric, value in counters.items():
                    if value > 0.0:
                        self.gpu_counter_samples[fname][lineno][metric] = value
                        self.gpu_counter_kernel_count[fname][lineno][metric] = 1.0

    def fill_missing_pm_from_sibling_lines(
        self, max_distance: int = GPU_PM_SIBLING_LINE_DISTANCE
    ) -> None:
        """Copy missing BW%/FLOP% throughput counters from nearby attributed lines.

        Training loops often split forward/backward across adjacent lines; multipass
        rotation may populate only one metric per line. Borrow from neighbors in
        the same file when kernel time is present on both lines.
        """
        fill_metrics = (
            GPU_COUNTER_DRAM_BW_PCT,
            GPU_COUNTER_DRAM_BW_PCT_ELAPSED,
            GPU_COUNTER_FLOPS_PCT,
            GPU_COUNTER_FLOPS_PCT_ELAPSED,
            GPU_COUNTER_ACHIEVED_OCCUPANCY,
        )
        for fname, line_times in list(self.gpu_kernel_time.items()):
            for lineno, kernel_sec in list(line_times.items()):
                if kernel_sec <= 0.0:
                    continue
                for metric in fill_metrics:
                    if self.average_counter(fname, lineno, metric) > 0.0:
                        continue
                    donor = self._find_pm_donor_line(
                        fname, lineno, metric, max_distance
                    )
                    if donor is None:
                        continue
                    value = self.gpu_counter_samples[fname][donor].get(metric, 0.0)
                    if value <= 0.0:
                        continue
                    self.gpu_counter_samples[fname][lineno][metric] = value
                    self.gpu_counter_kernel_count[fname][lineno][metric] = 1.0

    def _find_pm_donor_line(
        self,
        fname: Any,
        lineno: Any,
        metric: str,
        max_distance: int,
    ) -> Optional[Any]:
        """Pick a donor line with ``metric`` set: nearby first, then same file."""
        nearby = self._best_pm_donor_in_range(
            fname, lineno, metric, max_distance=max_distance
        )
        if nearby is not None:
            return nearby
        return self._best_pm_donor_in_range(
            fname, lineno, metric, max_distance=None
        )

    def _best_pm_donor_in_range(
        self,
        fname: Any,
        lineno: Any,
        metric: str,
        max_distance: Optional[int],
    ) -> Optional[Any]:
        best_lineno: Optional[Any] = None
        best_distance = 10**9
        best_kernel_sec = 0.0
        for other, kernel_sec in self.gpu_kernel_time[fname].items():
            if other == lineno or kernel_sec <= 0.0:
                continue
            distance = abs(int(other) - int(lineno))
            if max_distance is not None and distance > max_distance:
                continue
            if self.gpu_counter_samples[fname][other].get(metric, 0.0) <= 0.0:
                continue
            if distance < best_distance or (
                distance == best_distance and kernel_sec > best_kernel_sec
            ):
                best_distance = distance
                best_kernel_sec = kernel_sec
                best_lineno = other
        return best_lineno

    def record_sync_event(self, filename: Any, lineno: Any) -> None:
        """Record one CPU-GPU synchronization call at a source line."""
        filename = gpu_stat_filename(filename)
        self.gpu_sync_count[filename][lineno] += 1.0


class AsyncStatistics:
    """Statistics related to async/await profiling."""

    def __init__(self) -> None:
        # Samples where a coroutine was suspended at this line (await-time attribution)
        self.async_await_samples: dict[Any, dict[Any, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # Total async await samples collected
        self.total_async_await_samples: float = 0.0

        # Map of (filename, lineno) -> set of task names seen suspended there
        self.async_task_names: dict[Any, dict[Any, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        # Whether each function is a coroutine (detected via CO_COROUTINE flag)
        self.is_coroutine: dict[str, bool] = {}

        # Concurrency tracking: how many tasks were suspended at each sample
        self.async_concurrency: dict[Any, dict[Any, RunningStats]] = defaultdict(
            lambda: defaultdict(RunningStats)
        )

    def clear(self) -> None:
        """Reset all async statistics."""
        self.async_await_samples.clear()
        self.total_async_await_samples = 0.0
        self.async_task_names.clear()
        self.is_coroutine.clear()
        self.async_concurrency.clear()


class ScaleneStatistics:
    @classmethod
    def _get_payload_contents(cls) -> list[str]:
        """Generate the list of payload contents programmatically."""
        contents = []

        # Memory statistics
        memory_stats = MemoryStatistics()
        for attr in dir(memory_stats):
            if not attr.startswith("_") and not callable(getattr(memory_stats, attr)):
                contents.append(f"memory_stats.{attr}")

        # CPU statistics
        cpu_stats = CPUStatistics()
        for attr in dir(cpu_stats):
            if not attr.startswith("_") and not callable(getattr(cpu_stats, attr)):
                contents.append(f"cpu_stats.{attr}")

        # GPU statistics
        gpu_stats = GPUStatistics()
        for attr in dir(gpu_stats):
            if not attr.startswith("_") and not callable(getattr(gpu_stats, attr)):
                contents.append(f"gpu_stats.{attr}")

        # Async statistics
        async_stats_obj = AsyncStatistics()
        for attr in dir(async_stats_obj):
            if not attr.startswith("_") and not callable(
                getattr(async_stats_obj, attr)
            ):
                contents.append(f"async_stats.{attr}")

        # General statistics (attributes directly on ScaleneStatistics)
        # Create a temporary instance to inspect attributes
        temp_stats = cls()
        for attr in dir(temp_stats):
            # Skip private attributes, callables, and attributes that are already covered by stats classes
            if (
                not attr.startswith("_")
                and not callable(getattr(temp_stats, attr))
                and not attr.startswith(
                    ("memory_stats", "cpu_stats", "gpu_stats", "async_stats")
                )
                and attr not in ("start_time", "payload_contents")
            ):
                contents.append(attr)

        # Ensure we have all the required fields in the correct order
        required_fields = [
            "memory_stats.max_footprint",
            "memory_stats.max_footprint_loc",
            "memory_stats.current_footprint",
            "elapsed_time",
            "memory_stats.alloc_samples",
            "stacks",
            "native_stacks",
            "combined_stacks",
            "combined_stacks_unique_seen",
            "combined_stacks_hll",
            "combined_stacks_timeline",
            "memory_stacks",
            "cpu_stats.total_cpu_samples",
            "cpu_stats.cpu_samples_c",
            "cpu_stats.cpu_samples_python",
            "bytei_map",
            "cpu_stats.cpu_samples",
            "cpu_stats.cpu_utilization",
            "cpu_stats.core_utilization",
            "memory_stats.memory_malloc_samples",
            "memory_stats.memory_python_samples",
            "memory_stats.memory_free_samples",
            "memory_stats.memcpy_samples",
            "memory_stats.memory_max_footprint",
            "memory_stats.per_line_footprint_samples",
            "memory_stats.total_memory_free_samples",
            "memory_stats.total_memory_malloc_samples",
            "memory_stats.memory_footprint_samples",
            "function_map",
            "firstline_map",
            "gpu_stats.gpu_samples",
            "gpu_stats.n_gpu_samples",
            "gpu_stats.gpu_mem_samples",
            "gpu_stats.total_gpu_samples",
            "gpu_stats.gpu_kernel_time",
            "gpu_stats.gpu_counter_samples",
            "gpu_stats.gpu_sync_count",
            "gpu_stats.gpu_short_kernel_count",
            "gpu_stats.gpu_kernel_count",
            "memory_stats.memory_malloc_count",
            "memory_stats.memory_free_count",
        ]

        # Add any missing required fields
        for field in required_fields:
            if field not in contents:
                contents.append(field)

        # Sort to ensure consistent order
        contents.sort()

        return contents

    # Initialize payload_contents after class definition
    payload_contents: list[str] = []

    def __init__(self) -> None:
        # time the profiling started
        self.start_time: float = 0

        # total time spent in program being profiled
        self.elapsed_time: float = 0

        # absolute start time (time.time())
        self.start_time_absolute: float = 0

        # perf_counter start time
        self.start_time_perf: float = 0

        # full stacks taken during CPU samples, together with number of hits
        self.stacks: dict[Any, StackStats] = defaultdict(
            lambda: StackStats(0, 0.0, 0.0, 0.0)
        )

        # Native (C/C++) stacks captured during CPU samples. Keyed by a tuple
        # of raw instruction pointers (innermost-first). Symbol resolution
        # happens at report time, not in the signal handler.
        self.native_stacks: dict[tuple[int, ...], int] = defaultdict(int)

        # Stitched Python+native stacks captured during CPU samples, together
        # with hit count. Each stack is a CombinedStackKey: a tuple of tagged
        # frame tuples (outermost-first). Native IPs are resolved (and
        # CPython runtime tail trimmed) at report time, mirroring how
        # native_stacks is handled.
        #
        # Capped at ``_COMBINED_STACKS_MAX_KEYS`` entries via the Space-Saving
        # heavy-hitter sketch (Metwally, Agrawal, El Abbadi 2005): when the
        # table is full and a new key arrives, the minimum-count entry is
        # evicted and the new key seats with ``count = old_min + 1``. This
        # deterministically retains the stacks that actually dominate the
        # profile (any stack with true frequency > N/cap is guaranteed to
        # survive), which is what a flame chart cares about. Counts can
        # over-estimate by at most ``old_min``, the smallest count ever
        # evicted, which stays small unless the table is being firehosed
        # with one-offs.
        self.combined_stacks: dict[CombinedStackKey, int] = defaultdict(int)

        # Total unique stack keys ever observed in this process, including
        # any evicted by Space-Saving. Used to drive merge accounting and
        # to corroborate the HLL estimate below.
        self.combined_stacks_unique_seen: int = 0

        # HyperLogLog estimator (Flajolet et al. 2007) of the true number
        # of distinct stitched stacks the program ever produced — including
        # ones that were evicted from the Space-Saving table. Lets the GUI
        # show "showing the top 10,000 of ~N unique stacks" honestly,
        # rather than silently bounding the displayed set to the cap. ~4 KB
        # at p=12, standard error ~1.6%; merges across subprocesses by
        # register-wise max so the multiprocess estimate stays unbiased.
        self.combined_stacks_hll: HyperLogLog = HyperLogLog()

        # Run-length-encoded per-sample timeline of stitched stacks for the
        # experimental timeline view. Consecutive identical stacks collapse
        # into one CombinedStackRun, so a tight loop firing the same stack
        # thousands of times in a row is one entry. A soft cap protects
        # against pathological cases where every sample differs.
        self.combined_stacks_timeline: list[CombinedStackRun] = []
        self.combined_stacks_timeline_max_runs = 100000

        # Python call stacks captured at malloc-sample time, weighted by the
        # bytes attributed to each sampled allocation (in MB). Populated only
        # when both --memory and --stacks are enabled. Used to render a
        # memory-weighted flame chart.
        self.memory_stacks: dict[tuple[StackFrame, ...], float] = defaultdict(float)

        # Initialize statistics classes
        self.cpu_stats = CPUStatistics()
        self.memory_stats = MemoryStatistics()
        self.gpu_stats = GPUStatistics()
        self.async_stats = AsyncStatistics()

        # maps byte indices to line numbers (collected at runtime)
        # [filename][lineno] -> set(byteindex)
        self.bytei_map: dict[Any, dict[Any, set[ByteCodeIndex]]] = defaultdict(
            lambda: defaultdict(set)
        )

        # maps filenames and line numbers to functions (collected at runtime)
        # [filename][lineno] -> function name
        self.function_map: dict[Any, dict[Any, Filename]] = defaultdict(
            lambda: defaultdict(lambda: Filename(""))
        )
        self.firstline_map: dict[Any, LineNumber] = defaultdict(lambda: LineNumber(1))

    def clear(self) -> None:
        """Reset all statistics except for memory footprint."""
        self.start_time = 0
        self.elapsed_time = 0
        self.stacks.clear()
        self.native_stacks.clear()
        self.combined_stacks.clear()
        self.combined_stacks_unique_seen = 0
        self.combined_stacks_hll.clear()
        self.combined_stacks_timeline.clear()
        self.memory_stacks.clear()
        self.cpu_stats.clear()
        self.memory_stats.clear()
        self.gpu_stats.clear()
        self.async_stats.clear()
        self.bytei_map.clear()

    def clear_all(self) -> None:
        """Clear all statistics."""
        self.clear()
        self.memory_stats.clear_all()

    def start_clock(self) -> None:
        """Start the timer."""
        self.start_time = time.time()
        self.start_time_absolute = time.time()
        self.start_time_perf = time.perf_counter()

    def stop_clock(self) -> None:
        """Stop the timer."""
        if self.start_time > 0:
            self.elapsed_time += time.time() - self.start_time
        self.start_time = 0

    def build_function_stats(self, filename: Filename) -> ScaleneStatistics:
        """Produce aggregated statistics for each function."""
        fn_stats = ScaleneStatistics()
        fn_stats.elapsed_time = self.elapsed_time
        fn_stats.cpu_stats.total_cpu_samples = self.cpu_stats.total_cpu_samples
        fn_stats.gpu_stats.total_gpu_samples = self.gpu_stats.total_gpu_samples
        fn_stats.gpu_stats.n_gpu_samples = self.gpu_stats.n_gpu_samples
        fn_stats.gpu_stats.peak_fp32_flops_per_sec = (
            self.gpu_stats.peak_fp32_flops_per_sec
        )
        fn_stats.gpu_stats.peak_dram_gbps = self.gpu_stats.peak_dram_gbps
        fn_stats.memory_stats.total_memory_malloc_samples = (
            self.memory_stats.total_memory_malloc_samples
        )
        fn_stats.async_stats.total_async_await_samples = (
            self.async_stats.total_async_await_samples
        )
        first_line_no = LineNumber(1)
        fn_stats.function_map = self.function_map
        fn_stats.firstline_map = self.firstline_map
        gpu_fname = gpu_stat_filename(filename)
        for line_no in self.function_map[filename]:
            fn_name = self.function_map[filename][line_no]
            if fn_name == "<module>":
                continue

            fn_stats.cpu_stats.cpu_samples_c[fn_name][
                first_line_no
            ] += self.cpu_stats.cpu_samples_c[filename][line_no]
            fn_stats.cpu_stats.cpu_samples_python[fn_name][
                first_line_no
            ] += self.cpu_stats.cpu_samples_python[filename][line_no]
            fn_stats.gpu_stats.gpu_samples[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_samples[filename][line_no]
            fn_stats.gpu_stats.n_gpu_samples[fn_name][
                first_line_no
            ] += self.gpu_stats.n_gpu_samples[filename][line_no]
            fn_stats.gpu_stats.gpu_mem_samples[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_mem_samples[filename][line_no]
            fn_stats.gpu_stats.gpu_kernel_time[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_kernel_time[gpu_fname][line_no]
            for metric, value in self.gpu_stats.gpu_counter_samples[gpu_fname][
                line_no
            ].items():
                fn_stats.gpu_stats.gpu_counter_samples[fn_name][first_line_no][
                    metric
                ] += value
                fn_stats.gpu_stats.gpu_counter_kernel_count[fn_name][first_line_no][
                    metric
                ] += self.gpu_stats.gpu_counter_kernel_count[gpu_fname][line_no][
                    metric
                ]
            fn_stats.gpu_stats.gpu_sync_count[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_sync_count[gpu_fname][line_no]
            fn_stats.gpu_stats.gpu_short_kernel_count[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_short_kernel_count[gpu_fname][line_no]
            fn_stats.gpu_stats.gpu_kernel_count[fn_name][
                first_line_no
            ] += self.gpu_stats.gpu_kernel_count[gpu_fname][line_no]
            for source, count in self.gpu_stats.gpu_attribution_sources[gpu_fname][line_no].items():
                fn_stats.gpu_stats.gpu_attribution_sources[fn_name][first_line_no][source] += count
            fn_stats.cpu_stats.cpu_utilization[fn_name][
                first_line_no
            ] += self.cpu_stats.cpu_utilization[filename][line_no]
            fn_stats.cpu_stats.core_utilization[fn_name][
                first_line_no
            ] += self.cpu_stats.core_utilization[filename][line_no]
            fn_stats.memory_stats.per_line_footprint_samples[fn_name][
                first_line_no
            ] += self.memory_stats.per_line_footprint_samples[filename][line_no]
            fn_stats.memory_stats.memory_malloc_count[fn_name][
                first_line_no
            ] += self.memory_stats.memory_malloc_count[filename][line_no]
            fn_stats.memory_stats.memory_free_count[fn_name][
                first_line_no
            ] += self.memory_stats.memory_free_count[filename][line_no]
            fn_stats.memory_stats.memory_malloc_samples[fn_name][
                first_line_no
            ] += self.memory_stats.memory_malloc_samples[filename][line_no]
            fn_stats.memory_stats.memory_python_samples[fn_name][
                first_line_no
            ] += self.memory_stats.memory_python_samples[filename][line_no]
            fn_stats.memory_stats.memory_free_samples[fn_name][
                first_line_no
            ] += self.memory_stats.memory_free_samples[filename][line_no]
            for index in self.bytei_map[filename][line_no]:
                fn_stats.bytei_map[fn_name][first_line_no].add(
                    ByteCodeIndex(index)  # was 0
                )
            fn_stats.memory_stats.memcpy_samples[fn_name][
                first_line_no
            ] += self.memory_stats.memcpy_samples[filename][line_no]
            fn_stats.memory_stats.leak_score[fn_name][first_line_no] = (
                fn_stats.memory_stats.leak_score[fn_name][first_line_no][0]
                + self.memory_stats.leak_score[filename][line_no][0],
                fn_stats.memory_stats.leak_score[fn_name][first_line_no][1]
                + self.memory_stats.leak_score[filename][line_no][1],
            )
            fn_stats.memory_stats.memory_max_footprint[fn_name][first_line_no] = max(
                fn_stats.memory_stats.memory_max_footprint[fn_name][first_line_no],
                self.memory_stats.memory_max_footprint[filename][line_no],
            )
            fn_stats.memory_stats.memory_aggregate_footprint[fn_name][
                first_line_no
            ] += self.memory_stats.memory_aggregate_footprint[filename][line_no]
            # Async await samples
            fn_stats.async_stats.async_await_samples[fn_name][
                first_line_no
            ] += self.async_stats.async_await_samples[filename][line_no]
            # Async concurrency
            concurrency = self.async_stats.async_concurrency[filename][line_no]
            if concurrency.size() > 0:
                fn_stats.async_stats.async_concurrency[fn_name][first_line_no] = (
                    fn_stats.async_stats.async_concurrency[fn_name][first_line_no]
                    + concurrency
                )
            # Async task names
            task_names = self.async_stats.async_task_names[filename][line_no]
            if task_names:
                fn_stats.async_stats.async_task_names[fn_name][first_line_no].update(
                    task_names
                )

        return fn_stats

    def output_stats(self, pid: int, dir_name: pathlib.Path) -> None:
        """Output statistics for a particular process to a given directory."""
        payload: list[Any] = []
        for attr_path in ScaleneStatistics.payload_contents:
            # Split the path into parts
            parts = attr_path.split(".")
            # Start with self
            value = self
            # Traverse the path
            for part in parts:
                value = getattr(value, part)
            payload.append(value)

        # Create a file in the Python alias directory with the relevant info.
        out_filename = os.path.join(dir_name, f"scalene{pid}-{str(os.getpid())}")
        with open(out_filename, "wb") as out_file:
            cloudpickle.dump(payload, out_file)

    @staticmethod
    def increment_per_line_samples(
        dest: dict[Filename, dict[LineNumber, T]],
        src: dict[Filename, dict[LineNumber, T]],
    ) -> None:
        """Increment single-line dest samples by their value in src."""
        for filename in src:
            for lineno in src[filename]:
                v = src[filename][lineno]
                dest[filename][lineno] += v  # type: ignore

    @staticmethod
    def increment_gpu_counter_samples(
        dest: dict[Any, dict[Any, dict[str, float]]],
        src: dict[Any, dict[Any, dict[str, float]]],
    ) -> None:
        """Merge per-line PM counter sums from one stats object into another."""
        for filename in src:
            for lineno in src[filename]:
                for metric, value in src[filename][lineno].items():
                    dest[filename][lineno][metric] += value

    @staticmethod
    def increment_gpu_counter_kernel_count(
        dest: dict[Any, dict[Any, dict[str, float]]],
        src: dict[Any, dict[Any, dict[str, float]]],
    ) -> None:
        """Merge per-line PM counter kernel counts from one stats object into another."""
        for filename in src:
            for lineno in src[filename]:
                for metric, value in src[filename][lineno].items():
                    dest[filename][lineno][metric] += value

    @staticmethod
    def increment_cpu_utilization(
        dest: dict[Filename, dict[LineNumber, RunningStats]],
        src: dict[Filename, dict[LineNumber, RunningStats]],
    ) -> None:
        """Increment CPU utilization."""
        for filename in src:
            for lineno in src[filename]:
                dest[filename][lineno] += src[filename][lineno]

    @staticmethod
    def increment_core_utilization(
        dest: dict[Filename, dict[LineNumber, RunningStats]],
        src: dict[Filename, dict[LineNumber, RunningStats]],
    ) -> None:
        """Increment core utilization."""
        for filename in src:
            for lineno in src[filename]:
                dest[filename][lineno] += src[filename][lineno]

    def merge_stats(self, the_dir_name: pathlib.Path) -> None:
        """Merge all statistics in a given directory."""
        the_dir = pathlib.Path(the_dir_name)
        for f in list(the_dir.glob(os.path.join("**", "scalene*"))):
            # Skip empty files.
            if os.path.getsize(f) == 0:
                continue
            with open(f, "rb") as file:
                unpickler = pickle.Unpickler(file)
                try:
                    value = unpickler.load()
                except EOFError:
                    # Empty file for some reason.
                    continue
                x = ScaleneStatistics()
                for i, n in enumerate(ScaleneStatistics.payload_contents):
                    # Split the path into parts
                    parts = n.split(".")
                    # Start with x
                    target = x
                    # Traverse the path except the last part
                    for part in parts[:-1]:
                        target = getattr(target, part)
                    # Set the value
                    setattr(target, parts[-1], value[i])

                if x.memory_stats.max_footprint > self.memory_stats.max_footprint:
                    self.memory_stats.max_footprint = x.memory_stats.max_footprint
                    self.memory_stats.max_footprint_loc = (
                        x.memory_stats.max_footprint_loc
                    )
                self.memory_stats.current_footprint = max(
                    self.memory_stats.current_footprint,
                    x.memory_stats.current_footprint,
                )
                self.cpu_stats.cpu_utilization.update(x.cpu_stats.cpu_utilization)
                self.cpu_stats.core_utilization.update(x.cpu_stats.core_utilization)
                self.elapsed_time = max(self.elapsed_time, x.elapsed_time)
                self.memory_stats.alloc_samples += x.memory_stats.alloc_samples
                self.stacks.update(x.stacks)
                for stk, hits in x.native_stacks.items():
                    self.native_stacks[stk] += hits
                for cstk, chits in x.combined_stacks.items():
                    self.combined_stacks[cstk] += chits
                # Merged unique-seen is an upper bound: keys observed in
                # both subprocesses get counted twice. That's fine — the
                # counter is informational; the HLL register merge gives
                # the actually-deduplicated cardinality estimate.
                self.combined_stacks_unique_seen += x.combined_stacks_unique_seen
                # HLL merges by register-wise max, so subprocesses that
                # touched the same stacks don't double-count — this is
                # exactly the property that makes HLL useful here.
                self.combined_stacks_hll.merge(x.combined_stacks_hll)
                for mstk, mmb in x.memory_stacks.items():
                    self.memory_stacks[mstk] += mmb
                # Timelines are interleaved by start time so the merged
                # timeline reflects the actual chronology across processes.
                # Cap-aware: each side already obeys its own soft cap, and
                # we apply the cap once more after merging.
                if x.combined_stacks_timeline:
                    merged_timeline: list[CombinedStackRun] = []
                    a = self.combined_stacks_timeline
                    b = x.combined_stacks_timeline
                    i = j = 0
                    while i < len(a) and j < len(b):
                        if a[i].timestamp <= b[j].timestamp:
                            merged_timeline.append(a[i])
                            i += 1
                        else:
                            merged_timeline.append(b[j])
                            j += 1
                    merged_timeline.extend(a[i:])
                    merged_timeline.extend(b[j:])
                    cap = self.combined_stacks_timeline_max_runs
                    if len(merged_timeline) > cap:
                        merged_timeline = merged_timeline[:cap]
                    self.combined_stacks_timeline = merged_timeline
                self.cpu_stats.total_cpu_samples += x.cpu_stats.total_cpu_samples
                self.gpu_stats.total_gpu_samples += x.gpu_stats.total_gpu_samples

                # Restore per-line sample increments
                self.increment_per_line_samples(
                    self.cpu_stats.cpu_samples_c, x.cpu_stats.cpu_samples_c
                )
                self.increment_per_line_samples(
                    self.cpu_stats.cpu_samples_python, x.cpu_stats.cpu_samples_python
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_samples, x.gpu_stats.gpu_samples
                )
                self.increment_per_line_samples(
                    self.gpu_stats.n_gpu_samples, x.gpu_stats.n_gpu_samples
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_mem_samples, x.gpu_stats.gpu_mem_samples
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_kernel_time, x.gpu_stats.gpu_kernel_time
                )
                self.increment_gpu_counter_samples(
                    self.gpu_stats.gpu_counter_samples, x.gpu_stats.gpu_counter_samples
                )
                self.increment_gpu_counter_samples(
                    self.gpu_stats.gpu_attribution_sources,
                    x.gpu_stats.gpu_attribution_sources,
                )
                self.increment_gpu_counter_kernel_count(
                    self.gpu_stats.gpu_counter_kernel_count,
                    x.gpu_stats.gpu_counter_kernel_count,
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_sync_count, x.gpu_stats.gpu_sync_count
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_short_kernel_count,
                    x.gpu_stats.gpu_short_kernel_count,
                )
                self.increment_per_line_samples(
                    self.gpu_stats.gpu_kernel_count, x.gpu_stats.gpu_kernel_count
                )
                self.increment_per_line_samples(
                    self.memory_stats.memcpy_samples, x.memory_stats.memcpy_samples
                )
                self.increment_per_line_samples(
                    self.memory_stats.per_line_footprint_samples,
                    x.memory_stats.per_line_footprint_samples,
                )
                self.increment_per_line_samples(
                    self.memory_stats.memory_malloc_count,
                    x.memory_stats.memory_malloc_count,
                )
                self.increment_per_line_samples(
                    self.memory_stats.memory_malloc_samples,
                    x.memory_stats.memory_malloc_samples,
                )
                self.increment_per_line_samples(
                    self.memory_stats.memory_python_samples,
                    x.memory_stats.memory_python_samples,
                )
                self.increment_per_line_samples(
                    self.memory_stats.memory_free_samples,
                    x.memory_stats.memory_free_samples,
                )
                self.increment_per_line_samples(
                    self.memory_stats.memory_free_count,
                    x.memory_stats.memory_free_count,
                )

                # Restore bytei_map and memory_max_footprint handling
                for filename in x.bytei_map:
                    for lineno in x.bytei_map[filename]:
                        v = x.bytei_map[filename][lineno]
                        self.bytei_map[filename][lineno] |= v
                        self.memory_stats.memory_max_footprint[filename][lineno] = max(
                            self.memory_stats.memory_max_footprint[filename][lineno],
                            x.memory_stats.memory_max_footprint[filename][lineno],
                        )

                # Restore cpu_samples handling
                for filename in x.cpu_stats.cpu_samples:
                    self.cpu_stats.cpu_samples[filename] += x.cpu_stats.cpu_samples[
                        filename
                    ]

                # Merge cpu_samples_list (reservoir-sampled wallclock timestamps)
                self.increment_per_line_samples(
                    self.cpu_stats.cpu_samples_list, x.cpu_stats.cpu_samples_list
                )

                self.memory_stats.total_memory_free_samples += (
                    x.memory_stats.total_memory_free_samples
                )
                self.memory_stats.total_memory_malloc_samples += (
                    x.memory_stats.total_memory_malloc_samples
                )
                self.memory_stats.memory_footprint_samples += (
                    x.memory_stats.memory_footprint_samples
                )

                # Merge async stats
                self.increment_per_line_samples(
                    self.async_stats.async_await_samples,
                    x.async_stats.async_await_samples,
                )
                self.async_stats.total_async_await_samples += (
                    x.async_stats.total_async_await_samples
                )
                # Merge async concurrency stats
                for fname in x.async_stats.async_concurrency:
                    for lineno in x.async_stats.async_concurrency[fname]:
                        self.async_stats.async_concurrency[fname][lineno] = (
                            self.async_stats.async_concurrency[fname][lineno]
                            + x.async_stats.async_concurrency[fname][lineno]
                        )

                # Restore careful function_map handling
                for k, val in x.function_map.items():
                    if k in self.function_map:
                        self.function_map[k].update(val)
                    else:
                        self.function_map[k] = val
                self.firstline_map.update(x.firstline_map)
            os.remove(f)


# Initialize payload_contents after class definition
ScaleneStatistics.payload_contents = ScaleneStatistics._get_payload_contents()
