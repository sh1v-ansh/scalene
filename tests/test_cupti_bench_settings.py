import importlib.util
from pathlib import Path


def test_benchmark_honors_actual_size_iterations_and_warmup(monkeypatch):
    monkeypatch.setenv("SCALENE_GPU_GEMM_SIZE", "128")
    monkeypatch.setenv("SCALENE_GPU_BENCH_ITERS", "7")
    monkeypatch.setenv("SCALENE_GPU_BENCH_WARMUP", "0")
    path = Path(__file__).resolve().parents[1] / "test" / "cupti_bench.py"
    spec = importlib.util.spec_from_file_location("cupti_bench_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (module.SIZE, module.ITERS, module.WARMUP) == (128, 7, 0)
