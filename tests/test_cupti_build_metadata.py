"""Exercise package metadata without importing Scalene or optional PyTorch."""

import ast
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_setup_version_does_not_import_scalene_or_torch():
    script = '''
import importlib.abc, runpy, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "scalene"}:
            raise AssertionError("Package metadata imported " + name)
sys.meta_path.insert(0, Guard())
sys.argv = ["setup.py", "--version"]
runpy.run_path("setup.py", run_name="__main__")
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=ROOT,
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("modern", [False, True])
def test_cuda_discovery_rejects_missing_host_apis(tmp_path, monkeypatch, modern):
    import shutil

    root = tmp_path / "cuda"
    include = root / "extras" / "CUPTI" / "include"
    include.mkdir(parents=True)
    (include / "cupti.h").write_text("// CUPTI")
    api = ("cuptiProfilerHostGetSinglePassSets\n"
           "cuptiProfilerHostGetMetricsInSinglePassSet") if modern else "// old toolkit"
    (include / "cupti_profiler_host.h").write_text(api)
    tree = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
    definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "find_cuda")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    isdir = os.path.isdir
    paths = types.SimpleNamespace(
        join=os.path.join, dirname=os.path.dirname, exists=os.path.exists,
        isdir=lambda name: str(name).startswith(str(root)) and isdir(name),
    )
    namespace = {"Path": Path, "path": paths, "sys": sys, "environ": {"CUDA_PATH": str(root)}}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "setup.py", "exec"), namespace)
    found = namespace["find_cuda"]()
    assert (found is not None) == modern
