"""Python-side wrapper for Scalene's native CUPTI GPU profiling backend.

CUPTI is NVIDIA's profiling interface; it lets us collect detailed, per-kernel
GPU data (such as how long each kernel ran and hardware performance counters).
The heavy lifting happens in the native ``scalene_cupti_backend`` extension, and
this class is the only place in Scalene that talks to it.

The wrapper is written to never break a run. The native backend is optional: it
is only built when CUDA is present at install time, and even then it only works
on sufficiently modern GPUs (compute capability 7.0+). Whenever the backend is missing or the hardware is
unsupported, ``is_available()`` returns ``False`` and every other method becomes
a harmless no-op, so callers can use this class unconditionally.

GPU support: collecting performance counters relies on CUPTI's PM Sampling
feature, which is only available on Volta-generation cards and newer (compute
capability 7.0+). On Windows, PM Sampling also requires permission to access
GPU performance counters (NVIDIA Control Panel Developer settings, or run as
administrator). When PM Sampling is unavailable, kernel timing from the
Activity API still works; BW/F and AI columns stay empty.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

# The minimum GPU compute capability that supports CUPTI PM Sampling. 7.0 is
# the Volta generation; anything older (e.g. the Pascal-based 10-series at 6.x)
# cannot collect the performance counters.
_MIN_PM_COMPUTE_CAPABILITY: Tuple[int, int] = (7, 0)
# Activity API kernel timing works on Kepler and newer.
_MIN_ACTIVITY_COMPUTE_CAPABILITY: Tuple[int, int] = (3, 5)

# Drain record layout from scalene_cupti_backend.make_kernel_tuple:
# (filename, lineno, device_id, duration_ns, start_ns, end_ns, counters[, meta]).
_KERNEL_RECORD_LEN = 7
_KERNEL_RECORD_LEN_WITH_META = 8


def parse_kernel_record(
    record: tuple[Any, ...],
) -> Tuple[str, int, int, int, int, int, Dict[str, float], Dict[str, Any]]:
    """Parse a native drain tuple into attribution, timing, PM counters, and meta."""
    filename = str(record[0])
    lineno = int(record[1])
    device_id = int(record[2])
    duration_ns = int(record[3])
    meta: Dict[str, Any] = {}
    if len(record) >= _KERNEL_RECORD_LEN:
        start_ns = int(record[4])
        end_ns = int(record[5])
        counters_raw = record[6]
        counters = dict(counters_raw) if counters_raw else {}
        if len(record) >= _KERNEL_RECORD_LEN_WITH_META and isinstance(record[7], dict):
            meta = dict(record[7])
        return filename, lineno, device_id, duration_ns, start_ns, end_ns, counters, meta
    # Legacy tuples: counters only in element 4 when present.
    start_ns = 0
    end_ns = 0
    counters: Dict[str, float] = {}
    if len(record) > 4 and isinstance(record[4], dict):
        counters = dict(record[4])
    return filename, lineno, device_id, duration_ns, start_ns, end_ns, counters, meta


def _ensure_cuda_dll_paths() -> None:
    """Add CUDA/CUPTI directories to the DLL search path on Windows."""
    if sys.platform != "win32":
        return

    candidates: List[Path] = []
    for var in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
        if os.environ.get(var):
            candidates.append(Path(os.environ[var]))
    default = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if default.is_dir():
        for child in sorted(default.iterdir(), reverse=True):
            if child.is_dir():
                candidates.append(child)

    seen: set[str] = set()
    for root in candidates:
        for sub in ("bin", Path("extras") / "CUPTI" / "lib64"):
            directory = root / sub
            key = str(directory)
            if not directory.is_dir() or key in seen:
                continue
            seen.add(key)
            try:
                os.add_dll_directory(str(directory))
            except (AttributeError, OSError):
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get(
                    "PATH", ""
                )


class ScaleneCUPTI:
    """Detects GPU profiling support and forwards calls to the native backend.

    On construction it determines whether CUPTI profiling can run on this
    machine; afterwards, ``is_available()`` tells callers whether to use it.
    """

    def __init__(self) -> None:
        self._backend = None
        self._available = False
        self._supports_pm = False
        self._pm_enabled = True
        self._pm_mode = 0
        self._num_gpus = 0
        self._compute_capabilities: List[Tuple[int, int]] = []

        # Step 1: import the native backend. It only exists if CUDA was found
        # when Scalene was built, so a failed import just means CUPTI profiling
        # is not available on this install.
        try:
            _ensure_cuda_dll_paths()
            from scalene import scalene_cupti_backend as backend
        except ImportError:
            return
        if not getattr(backend, "is_available", lambda: False)():
            return
        self._backend = backend

        # Step 2: find the installed GPUs and their compute capabilities, using
        # NVML. If this fails for any reason we leave the wrapper unavailable.
        self._probe_devices()
        if self._num_gpus == 0:
            return

        # Step 3: PM Sampling requires Volta+ on every GPU. Activity API kernel
        # timing is available on older GPUs when --no-gpu-pm is used.
        self._supports_pm = all(
            cc >= _MIN_PM_COMPUTE_CAPABILITY for cc in self._compute_capabilities
        )
        self._available = all(
            cc >= _MIN_ACTIVITY_COMPUTE_CAPABILITY
            for cc in self._compute_capabilities
        )

    def _probe_devices(self) -> None:
        with contextlib.suppress(Exception):
            import pynvml

            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            caps: List[Tuple[int, int]] = []
            for i in range(n):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                caps.append((int(major), int(minor)))
            self._num_gpus = n
            self._compute_capabilities = caps

    # --- Capability queries -------------------------------------------------

    def is_available(self) -> bool:
        """Whether CUPTI profiling can be used (backend built and GPUs supported)."""
        return self._available

    def supports_pm_sampling(self) -> bool:
        """Whether every detected GPU supports CUPTI PM Sampling (Volta or newer)."""
        return self._supports_pm

    def set_pm_enabled(self, enabled: bool) -> None:
        """Enable or disable PM Sampling (Activity kernel timing is unaffected)."""
        self._pm_enabled = enabled
        if self._backend is not None:
            setter = getattr(self._backend, "set_pm_enabled", None)
            if setter is not None:
                setter(enabled)

    def pm_enabled(self) -> bool:
        return self._pm_enabled

    def num_gpus(self) -> int:
        return self._num_gpus

    def compute_capabilities(self) -> List[Tuple[int, int]]:
        return list(self._compute_capabilities)

    # --- Profiling lifecycle ------------------------------------------------
    #
    # These forward to the native backend when profiling is supported, and do
    # nothing otherwise. Each backend call is looked up defensively so that the
    # wrapper stays usable even against a backend build that predates a given
    # entry point.

    def torch_attribution(self, should_trace: Any) -> Any:
        """Create an optional source adapter; never start torch.profiler."""
        if not self._available:
            raise RuntimeError("PyTorch source attribution requires the native CUPTI backend")
        from scalene.scalene_cupti_torch import CUPTITorchAttribution

        return CUPTITorchAttribution(self._backend, should_trace)

    def collection_diagnostics(self) -> dict:
        """Return optional native coverage diagnostics without claiming correctness."""
        query = getattr(self._backend, "collection_diagnostics", None)
        return dict(query()) if callable(query) else {}

    def start(self) -> None:
        """Begin CUPTI profiling (Callback/Activity/PM sessions)."""
        if self._available:
            self._call_backend("start")

    def stop(self) -> None:
        """Stop CUPTI profiling and tear down sessions."""
        if self._available:
            self._call_backend("stop")

    def flush(self) -> None:
        """Force a CUPTI Activity buffer flush.

        Called on every 100Hz tick and once more at teardown so that kernels
        finishing after the last tick are not lost from short programs.
        """
        if self._available:
            self._call_backend("flush")

    def drain(self, force: bool = False) -> list:
        """Return and clear finished GPU kernel records collected so far.

        Each record is a 7-tuple ``(filename, lineno, device_id, duration_ns,
        start_ns, end_ns, counters)`` where ``counters`` is a ``dict[str, float]``
        of PM Sampling values for that kernel's window (possibly empty). Older
        backends may omit ``start_ns``/``end_ns``; use ``parse_kernel_record()``.

        When ``force`` is True, drain every pending kernel even if PM counters
        have not attached yet (used once at profile stop while PM is still active).
        Returns an empty list when profiling is unavailable.
        """
        if self._available and self._backend is not None:
            drain = getattr(self._backend, "drain", None)
            if drain is not None:
                return list(drain(force))
        return []

    def drain_sync_events(self) -> list:
        """Return and clear CPU-GPU synchronization events collected so far.

        Each record is ``(filename, lineno)`` for a ``cudaDeviceSynchronize``
        call intercepted by the backend. Returns an empty list when profiling
        is unavailable or the backend does not yet implement sync tracking.
        """
        if self._available and self._backend is not None:
            drain_sync = getattr(self._backend, "drain_sync_events", None)
            if drain_sync is not None:
                return list(drain_sync())
        return []

    def query_pm_window(self, start_ns: int, end_ns: int) -> Dict[str, float]:
        """Return PM counters overlapping an Activity timestamp window."""
        if (
            not self._available
            or not self._pm_enabled
            or self._backend is None
            or start_ns >= end_ns
        ):
            return {}
        query = getattr(self._backend, "query_pm_window", None)
        if query is None:
            return {}
        result = query(start_ns, end_ns)
        return dict(result) if result else {}

    def set_pm_mode(self, mode: Union[bool, int] = False) -> None:
        """Select sampled (False/0), multi-pass (True/1), or range (2) PM mode."""
        if mode is True:
            self._pm_mode = 1
        elif mode is False:
            self._pm_mode = 0
        else:
            self._pm_mode = int(mode)
        if self._backend is not None:
            setter = getattr(self._backend, "set_pm_mode", None)
            if setter is not None:
                setter(self._pm_mode)

    @property
    def pm_mode(self) -> int:
        """Native PM mode: 0 sampled, 1 multipass, 2 range."""
        return self._pm_mode

    def set_range_targets(self, targets: list[tuple[str, int]]) -> None:
        """Set file:line targets for range (precise) profiling."""
        if self._backend is not None:
            setter = getattr(self._backend, "set_range_targets", None)
            if setter is not None:
                setter([(p, ln) for p, ln in targets])

    def set_preferred_pm_slot(self, slot_index: int) -> None:
        """Prefer one metric slot in single-pass mode (-1 = auto)."""
        if self._backend is not None:
            setter = getattr(self._backend, "set_preferred_pm_slot", None)
            if setter is not None:
                setter(slot_index)

    def maybe_rotate_pm_pass(self, device_index: int = -1) -> None:
        """Rotate multi-pass PM when the interval elapsed (no-op in sampled mode)."""
        if self._available and self._backend is not None:
            rotate = getattr(self._backend, "maybe_rotate_pm_pass", None)
            if rotate is not None:
                rotate(device_index)

    def primary_device(self) -> int:
        """CUDA device index from recent kernel activity (0 if unknown)."""
        if self._available and self._backend is not None:
            getter = getattr(self._backend, "primary_device", None)
            if getter is not None:
                return int(getter())
        return 0

    def finalize_multipass(self) -> None:
        """Archive the final multi-pass PM samples before profile stop."""
        if self._available and self._backend is not None:
            finalize = getattr(self._backend, "finalize_multipass", None)
            if finalize is not None:
                finalize()

    def drain_range_merged(
        self,
    ) -> List[Tuple[str, int, Dict[str, float], Dict[str, Any]]]:
        """Return cumulative exact counters for range-mode target lines."""
        if not self._available or self._pm_mode != 2 or self._backend is None:
            return []
        drain = getattr(self._backend, "drain_range_merged", None)
        if drain is None:
            return []
        rows = drain()
        out: List[Tuple[str, int, Dict[str, float], Dict[str, Any]]] = []
        for item in rows:
            if not isinstance(item, tuple) or len(item) < 3:
                continue
            fname, lineno, counters = item[0], item[1], item[2]
            meta: Dict[str, Any] = {}
            if len(item) >= 4 and isinstance(item[3], dict):
                meta = dict(item[3])
            if isinstance(counters, dict):
                out.append((str(fname), int(lineno), dict(counters), meta))
        return out

    def _call_backend(self, name: str) -> None:
        if self._backend is None:
            return
        fn = getattr(self._backend, name, None)
        if fn is not None:
            fn()
