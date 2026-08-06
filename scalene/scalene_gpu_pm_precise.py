"""Resolve ``--gpu-pm-precise`` targets (auto discovery, hot lines from profile)."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from argparse import Namespace
from typing import Any, List, Optional, Sequence, Tuple

from scalene.scalene_cupti_metrics import parse_gpu_pm_precise

GpuLineTarget = Tuple[str, int]

GPU_PM_PRECISE_AUTO = "auto"
GPU_PM_PRECISE_HOT = "hot"


def gpu_pm_precise_is_special(value: Optional[str]) -> bool:
    if not value:
        return False
    return value.strip().lower() in (GPU_PM_PRECISE_AUTO, GPU_PM_PRECISE_HOT)


def format_gpu_pm_precise_targets(targets: Sequence[GpuLineTarget]) -> str:
    """Format targets for ``--gpu-pm-precise`` (comma-separated file:line)."""
    parts: List[str] = []
    for path, lineno in targets:
        parts.append(f"{path}:{lineno}")
    return ",".join(parts)


def find_hottest_gpu_lines_from_profile(
    profile: dict[str, Any], top_n: int = 1
) -> List[GpuLineTarget]:
    """Return up to ``top_n`` (path, lineno) pairs with largest kernel time."""
    ranked: List[Tuple[str, int, float]] = []
    for fname, fdata in profile.get("files", {}).items():
        if not isinstance(fdata, dict):
            continue
        for line in fdata.get("lines", []):
            if not isinstance(line, dict):
                continue
            kernel_sec = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
            if kernel_sec <= 0.0:
                continue
            lineno = int(line.get("lineno", 0) or 0)
            if lineno <= 0:
                continue
            ranked.append((str(fname), lineno, kernel_sec))
    ranked.sort(key=lambda item: (-item[2], item[0], item[1]))
    return [(path, lineno) for path, lineno, _kernel in ranked[: max(1, top_n)]]


def load_profile_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"profile JSON root must be an object: {path}")
    return data


def resolve_hot_lines_from_profile(
    profile_path: str, top_n: int = 1
) -> List[GpuLineTarget]:
    profile = load_profile_json(os.path.abspath(os.path.expanduser(profile_path)))
    if not profile.get("cupti_gpu"):
        raise ValueError(
            f"profile has no CUPTI GPU data (cupti_gpu false): {profile_path}"
        )
    targets = find_hottest_gpu_lines_from_profile(profile, top_n=top_n)
    if not targets:
        raise ValueError(
            f"no lines with GPU kernel time in profile: {profile_path}"
        )
    return targets


def _discovery_scalene_command(
    args: Namespace, discover_out: str, left: Sequence[str]
) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        "-u",
        "-m",
        "scalene",
        "run",
        "--gpu",
        "--gpu-pm-multipass",
        "--no-browser",
        "-o",
        discover_out,
    ]
    if getattr(args, "profile_all", False):
        cmd.append("--profile-all")
    profile_only = getattr(args, "profile_only", "") or ""
    if profile_only:
        cmd.extend(["--profile-only", profile_only])
    profile_exclude = getattr(args, "profile_exclude", "") or ""
    if profile_exclude:
        cmd.extend(["--profile-exclude", profile_exclude])
    if getattr(args, "profile_system_libraries", False):
        cmd.append("--profile-system-libraries")
    cmd.append("---")
    cmd.extend(left)
    return cmd


def run_auto_discovery_pass(
    args: Namespace, left: Sequence[str]
) -> List[GpuLineTarget]:
    """Run a multipass discovery profile in a subprocess; return hottest line(s)."""
    fd, discover_path = tempfile.mkstemp(
        prefix="scalene-precise-auto-", suffix=".json"
    )
    os.close(fd)
    cmd = _discovery_scalene_command(args, discover_out=discover_path, left=left)
    print(
        "Scalene: --gpu-pm-precise=auto pass 1/2 (multipass discovery)…",
        file=sys.stderr,
    )
    try:
        result = subprocess.run(
            cmd,
            cwd=os.getcwd(),
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"discovery pass exited with code {result.returncode}"
            )
        profile = load_profile_json(discover_path)
        targets = find_hottest_gpu_lines_from_profile(profile, top_n=1)
        if not targets:
            raise ValueError(
                "discovery pass produced no lines with GPU kernel time"
            )
        return targets
    finally:
        with contextlib.suppress(OSError):
            os.remove(discover_path)


def resolve_gpu_pm_precise_for_run(
    args: Namespace, left: Sequence[str]
) -> Optional[str]:
    """Expand auto/hot precise modes to explicit file:line targets.

    Returns the resolved ``gpu_pm_precise`` string, or ``None`` when precise
    mode is not requested.
    """
    raw = getattr(args, "gpu_pm_precise", "") or ""
    text = raw.strip()
    if not text:
        return None

    lowered = text.lower()
    if lowered == GPU_PM_PRECISE_AUTO:
        profile_path = getattr(args, "gpu_pm_precise_from_profile", "") or ""
        if profile_path:
            top_n = int(getattr(args, "gpu_pm_precise_top", 1) or 1)
            targets = resolve_hot_lines_from_profile(profile_path, top_n=top_n)
            print(
                "Scalene: --gpu-pm-precise=auto using hottest line(s) from "
                f"{profile_path} (skipping discovery pass).",
                file=sys.stderr,
            )
        else:
            targets = run_auto_discovery_pass(args, left)
        resolved = format_gpu_pm_precise_targets(
            [(os.path.realpath(path), lineno) for path, lineno in targets]
        )
        path, lineno = targets[0]
        print(
            f"Scalene: --gpu-pm-precise=auto pass 2/2 (range on {path}:{lineno}).",
            file=sys.stderr,
        )
        return resolved

    if lowered == GPU_PM_PRECISE_HOT:
        profile_path = getattr(args, "gpu_pm_precise_from_profile", "") or ""
        if not profile_path:
            raise ValueError(
                "--gpu-pm-precise=hot requires --gpu-pm-precise-from-profile=PATH"
            )
        top_n = int(getattr(args, "gpu_pm_precise_top", 1) or 1)
        targets = resolve_hot_lines_from_profile(profile_path, top_n=top_n)
        resolved = format_gpu_pm_precise_targets(
            [(os.path.realpath(path), lineno) for path, lineno in targets]
        )
        return resolved

    explicit = parse_gpu_pm_precise(text)
    if not explicit:
        raise ValueError(
            f"invalid --gpu-pm-precise value {raw!r}; use file:line, auto, or hot"
        )
    return format_gpu_pm_precise_targets(
        [(os.path.realpath(path), lineno) for path, lineno in explicit]
    )
