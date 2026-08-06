"""Library profiler registry behavior when CUPTI owns GPU profiling."""

from __future__ import annotations

from scalene.scalene_library_profiler import ScaleneLibraryProfiler
from scalene.scalene_library_registry import (
    _skip_profiler_for_cupti,
    set_cupti_owns_gpu_profiling,
)


class _NamedProfiler(ScaleneLibraryProfiler):
    def __init__(self, profiler_name: str) -> None:
        super().__init__()
        self._profiler_name = profiler_name

    @property
    def name(self) -> str:
        return self._profiler_name

    def is_available(self) -> bool:
        return True

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def test_skip_tensorflow_and_pytorch_when_cupti_owns_gpu() -> None:
    set_cupti_owns_gpu_profiling(True)
    try:
        assert _skip_profiler_for_cupti(_NamedProfiler("TensorFlow")) is True
        assert _skip_profiler_for_cupti(_NamedProfiler("PyTorch")) is True
        assert _skip_profiler_for_cupti(_NamedProfiler("JAX")) is False
    finally:
        set_cupti_owns_gpu_profiling(False)
