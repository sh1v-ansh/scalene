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
from typing import List, Tuple

# The minimum GPU compute capability that supports CUPTI PM Sampling. 7.0 is
# the Volta generation; anything older (e.g. the Pascal-based 10-series at 6.x)
# cannot collect the performance counters and is treated as unsupported.
_MIN_COMPUTE_CAPABILITY: Tuple[int, int] = (7, 0)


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

        # Step 3: PM Sampling must be supported on every GPU we might profile, so
        # we require all of them to meet the minimum compute capability. If even
        # one is too old, profiling stays off and Scalene uses NVML instead.
        self._supports_pm = all(
            cc >= _MIN_COMPUTE_CAPABILITY for cc in self._compute_capabilities
        )
        self._available = self._supports_pm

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

    def drain(self) -> list:
        """Return and clear finished GPU kernel records collected so far.

        Each record is a tuple ``(filename, lineno, device_id, duration_ns)``,
        optionally followed by a fifth element: a ``dict[str, float]`` of PM
        Sampling counter values for that kernel's execution window. The backend
        has already matched each kernel to the Python line that launched it.
        Returns an empty list when profiling is unavailable.
        """
        if self._available and self._backend is not None:
            drain = getattr(self._backend, "drain", None)
            if drain is not None:
                return list(drain())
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

    def _call_backend(self, name: str) -> None:
        if self._backend is None:
            return
        fn = getattr(self._backend, name, None)
        if fn is not None:
            fn()
