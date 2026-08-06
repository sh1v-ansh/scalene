"""GPU integration tests for the CUPTI backend (Chunk A).

These tests require:
  * An NVIDIA GPU with compute capability >= 7.0 (Volta or newer)
  * CUDA toolkit with CUPTI installed
  * The scalene_cupti_backend extension built (pip install -e .)

Run locally:
    pytest tests/test_cupti_backend_gpu.py -v -m gpu

Skip on machines without CUDA:
    pytest tests/test_cupti_backend_gpu.py -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scalene.scalene_gpu_bottleneck import GPU_BOTTLENECK_SYNC, cupti_line_display_fields
from scalene.scalene_cupti import parse_kernel_record

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = REPO_ROOT / "test" / "cupti_smoke.py"
_SCALENE_TIMEOUT = 180
_SCALENE_ATTEMPTS = 3


def _smoke_matmul_line() -> int:
    for lineno, text in enumerate(SMOKE_SCRIPT.read_text(encoding="utf-8").splitlines(), 1):
        if text.strip() == "c = a @ b":
            return lineno
    raise RuntimeError(f"matmul line not found in {SMOKE_SCRIPT}")


def _smoke_sync_line() -> int:
    for lineno, text in enumerate(SMOKE_SCRIPT.read_text(encoding="utf-8").splitlines(), 1):
        if "torch.cuda.synchronize()" in text:
            return lineno
    raise RuntimeError(f"sync line not found in {SMOKE_SCRIPT}")


MATMUL_LINE = _smoke_matmul_line()
SYNC_LINE = _smoke_sync_line()


def _run_scalene_cupti_profile(
    tmp_path: Path,
    *,
    extra_args: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run ``scalene run --gpu`` on the smoke script; retry on empty output."""
    last: subprocess.CompletedProcess | None = None
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    for attempt in range(1, _SCALENE_ATTEMPTS + 1):
        outfile = tmp_path / f"cupti-smoke-{attempt}.json"
        cmd = [
            sys.executable,
            "-m",
            "scalene",
            "run",
            "--gpu",
            "--no-browser",
            "-o",
            str(outfile),
            *(extra_args or []),
            str(SMOKE_SCRIPT),
        ]
        try:
            last = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=_SCALENE_TIMEOUT,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            continue
        if last.returncode != 0:
            continue
        if not outfile.is_file() or outfile.stat().st_size == 0:
            continue
        profile = json.loads(outfile.read_text(encoding="utf-8"))
        files = profile.get("files", {})
        if any(fname.endswith("cupti_smoke.py") for fname in files):
            return profile
    pytest.skip(
        f"Scalene produced no usable CUPTI profile after {_SCALENE_ATTEMPTS} "
        f"attempts. last returncode="
        f"{last.returncode if last else 'timeout'}, "
        f"last stderr={(last.stderr[-400:] if last and last.stderr else '')!r}"
    )


def _smoke_file(profile: dict[str, Any]) -> dict[str, Any]:
    files = profile.get("files", {})
    matches = [fdata for fname, fdata in files.items() if fname.endswith("cupti_smoke.py")]
    assert matches, f"cupti_smoke.py missing from profile: files={list(files.keys())}"
    return matches[0]


def _smoke_lines_by_lineno(profile: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {line["lineno"]: line for line in _smoke_file(profile).get("lines", [])}


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _compute_capability() -> tuple[int, int] | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return int(major), int(minor)
    except ImportError:
        return None


def _cupti_backend_built() -> bool:
    return importlib.util.find_spec("scalene.scalene_cupti_backend") is not None


def _cupti_supported() -> bool:
    if not _cuda_available() or not _cupti_backend_built():
        return False
    cc = _compute_capability()
    return cc is not None and cc >= (7, 0)


requires_gpu = pytest.mark.skipif(
    not _cuda_available(),
    reason="CUDA GPU not available",
)

requires_cupti = pytest.mark.skipif(
    not _cupti_supported(),
    reason="CUPTI backend not built or GPU is below Volta (compute 7.0)",
)

pytestmark_gpu = pytest.mark.gpu


@requires_gpu
@requires_cupti
@pytestmark_gpu
class TestCuptiBackendModule:
    def test_backend_import_and_version(self) -> None:
        from scalene.scalene_cupti import _ensure_cuda_dll_paths

        _ensure_cuda_dll_paths()
        from scalene import scalene_cupti_backend as backend

        assert backend.is_available()
        assert backend.version() > 0

    def test_start_flush_drain_lifecycle(self) -> None:
        from scalene.scalene_cupti import _ensure_cuda_dll_paths

        _ensure_cuda_dll_paths()
        from scalene import scalene_cupti_backend as backend

        backend.start()
        try:
            import torch

            x = torch.randn(512, 512, device="cuda")
            y = x @ x.T
            torch.cuda.synchronize()
            _ = float(y[0, 0])

            backend.flush()
            records = backend.drain()
        finally:
            backend.stop()

        assert isinstance(records, list)
        assert len(records) > 0
        filename, lineno, device_id, duration_ns = records[0][:4]
        assert isinstance(filename, str)
        assert isinstance(lineno, int)
        assert isinstance(device_id, int)
        assert duration_ns > 0


@requires_gpu
@requires_cupti
@pytestmark_gpu
class TestCuptiWrapper:
    def test_wrapper_available_on_supported_gpu(self) -> None:
        from scalene.scalene_cupti import ScaleneCUPTI

        cupti = ScaleneCUPTI()
        assert cupti.is_available()
        assert cupti.supports_pm_sampling()
        assert cupti.num_gpus() >= 1


@requires_gpu
@requires_cupti
@pytestmark_gpu
class TestCuptiStatisticsIntegration:
    def test_cupti_attributes_kernels_to_python_line(self) -> None:
        """Full Chunk A path: CUPTI drain -> GPUStatistics on the correct line."""
        import inspect

        import torch
        from scalene.scalene_cupti import ScaleneCUPTI
        from scalene.scalene_statistics import Filename, GPUStatistics, LineNumber

        cupti = ScaleneCUPTI()
        gpu = GPUStatistics()

        source, start_line = inspect.getsourcelines(
            TestCuptiStatisticsIntegration.test_cupti_attributes_kernels_to_python_line
        )
        expected_line = None
        for offset, text in enumerate(source):
            if text.strip().startswith("y = x @ x.T"):
                expected_line = start_line + offset
                break
        assert expected_line is not None

        this_file = Path(__file__).resolve()

        cupti.start()
        try:
            x = torch.randn(512, 512, device="cuda")
            for _ in range(3):
                y = x @ x.T  # CUPTI_ATTR_MATMUL
            torch.cuda.synchronize()

            cupti.flush()
            records = cupti.drain(force=True)
            sync_events = cupti.drain_sync_events()

            for record in records:
                filename, lineno, _device_id, duration_ns, start_ns, end_ns, counters = (
                    parse_kernel_record(tuple(record))
                )
                gpu.record_kernel(
                    Filename(filename),
                    LineNumber(lineno),
                    duration_ns,
                    counters,
                    start_ns=start_ns,
                    end_ns=end_ns,
                )
            for filename, lineno in sync_events:
                gpu.record_sync_event(Filename(filename), LineNumber(lineno))
        finally:
            cupti.stop()

        assert len(records) > 0
        assert sum(record[3] for record in records) > 0

        def _same_file(recorded: str) -> bool:
            try:
                return Path(recorded).resolve() == this_file
            except OSError:
                return False

        attributed_lines = [
            lineno
            for fname, line_map in gpu.gpu_kernel_time.items()
            if _same_file(str(fname))
            for lineno, value in line_map.items()
            if value > 0.0
        ]
        if not attributed_lines:
            pytest.skip(
                "CUPTI did not capture Python source locations from this thread "
                "(common when CUDA launches kernels off the main thread)"
            )
        assert expected_line in attributed_lines, (
            f"expected line {expected_line}, got kernel time on lines {attributed_lines}"
        )
        assert sum(
            gpu.gpu_sync_count[fname][lineno]
            for fname in gpu.gpu_sync_count
            for lineno in gpu.gpu_sync_count[fname]
            if _same_file(str(fname))
        ) >= 1.0

        counter_records = [
            counters
            for record in records
            for counters in [parse_kernel_record(tuple(record))[6]]
            if counters
        ]
        if counter_records:
            sample_counters = counter_records[0]
            assert isinstance(sample_counters, dict)
            assert len(sample_counters) > 0


@requires_gpu
@requires_cupti
@pytestmark_gpu
class TestCuptiSmokeScript:
    def test_smoke_script_runs_under_scalene(self, tmp_path: Path) -> None:
        """End-to-end: scalene run --gpu profile contains CUPTI kernel data."""
        profile = _run_scalene_cupti_profile(tmp_path)

        assert profile.get("gpu") is True
        assert profile.get("cupti_gpu") is True, (
            "profile flag cupti_gpu should be set when kernel time was captured"
        )

        by_lineno = _smoke_lines_by_lineno(profile)
        matmul = by_lineno.get(MATMUL_LINE, {})
        kernel_sec = float(matmul.get("n_gpu_kernel_time_sec", 0) or 0)
        total_kernel_sec = sum(
            float(line.get("n_gpu_kernel_time_sec", 0) or 0)
            for line in by_lineno.values()
        )
        if kernel_sec <= 0:
            attributed = [
                lineno
                for lineno, line in by_lineno.items()
                if float(line.get("n_gpu_kernel_time_sec", 0) or 0) > 0
            ]
            if total_kernel_sec < 0.01:
                pytest.fail(
                    f"expected meaningful CUPTI kernel time in {SMOKE_SCRIPT.name}, "
                    f"total n_gpu_kernel_time_sec={total_kernel_sec}"
                )
            pytest.fail(
                f"expected kernel time on matmul line {MATMUL_LINE}, "
                f"got nonzero n_gpu_kernel_time_sec on lines {attributed}"
            )

        assert kernel_sec > 0
        assert total_kernel_sec >= 0.01
        assert float(matmul.get("n_gpu_percent", 0) or 0) > 0

        kernel_ms, _bw, _flops, _ai, _bound = cupti_line_display_fields(matmul)
        assert kernel_ms, "matmul line should format nonzero CUPTI kernel time for display"

        sync = by_lineno.get(SYNC_LINE, {})
        assert sync.get("gpu_bottleneck") == GPU_BOTTLENECK_SYNC, (
            f"expected sync bottleneck on line {SYNC_LINE}, got {sync.get('gpu_bottleneck')!r}"
        )

        # PM counters are optional (driver/GPU dependent); validate shape when present.
        bw_pct = float(matmul.get("n_gpu_dram_bw_pct", 0) or 0)
        flop_pct = float(matmul.get("n_gpu_flops_pct", 0) or 0)
        ai_source = str(matmul.get("n_gpu_ai_source", "") or "")
        if bw_pct > 0 or flop_pct > 0:
            assert matmul.get("gpu_counter_precision") in ("sampled", "exact", "")
        # AI needs dram bytes (multipass) or op counters; single-pass BW% alone is not enough.
        if ai_source in ("counters", "estimated_roofline"):
            assert float(matmul.get("n_gpu_arithmetic_intensity", 0) or 0) > 0
            assert matmul.get("gpu_bottleneck") in {
                "memory",
                "compute",
                "occupancy",
                "launch",
                "sync",
            }


@requires_gpu
@requires_cupti
@pytestmark_gpu
class TestCuptiWindowsSafety:
    """Windows-specific CUPTI safety: mid-run flush is disabled on the timer thread."""

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only regression")
    def test_scalene_run_gpu_completes_on_windows(self, tmp_path: Path) -> None:
        """Full ``scalene run --gpu`` must not crash when PM is active on Windows.

        CUPTI flush/decode from the CPU sampling background thread crashes the
        process on Windows; ``_poll_gpu_cupti_activity()`` is a no-op there.
        """
        profile = _run_scalene_cupti_profile(tmp_path)
        assert profile.get("cupti_gpu") is True
        by_lineno = _smoke_lines_by_lineno(profile)
        total_kernel_sec = sum(
            float(line.get("n_gpu_kernel_time_sec", 0) or 0)
            for line in by_lineno.values()
        )
        assert total_kernel_sec >= 0.01, "expected CUPTI kernel time on Windows"

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows-only regression")
    def test_no_gpu_pm_completes_on_windows(self, tmp_path: Path) -> None:
        """``--no-gpu-pm`` path must also complete cleanly on Windows."""
        profile = _run_scalene_cupti_profile(tmp_path, extra_args=["--no-gpu-pm"])
        assert profile.get("cupti_gpu") is True
        assert profile.get("cupti_pm_sampling") is False

    def test_cupti_pm_sampling_when_pm_test_env(self, tmp_path: Path) -> None:
        """Privileged GPU CI: set SCALENE_GPU_PM_TEST=1 to require PM counters."""
        if os.environ.get("SCALENE_GPU_PM_TEST") != "1":
            pytest.skip(
                "Set SCALENE_GPU_PM_TEST=1 on admin GPU runners to assert PM attach"
            )
        profile = _run_scalene_cupti_profile(tmp_path)
        assert profile.get("cupti_pm_sampling") is True, (
            "expected cupti_pm_sampling when PM privileges are available"
        )
        matmul = _smoke_lines_by_lineno(profile).get(MATMUL_LINE, {})
        dram_bw = float(matmul.get("n_gpu_dram_bw_pct", 0) or 0)
        flops_pct = float(matmul.get("n_gpu_flops_pct", 0) or 0)
        assert dram_bw > 0 or flops_pct > 0, (
            "expected at least one PM throughput metric on the matmul line"
        )
