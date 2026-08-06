"""Measure Scalene --gpu (CUPTI + PM) overhead vs bare cupti_bench.

Runs N iterations of bare and profiled execution, reports median wall time
from cupti_bench's internal timer (the profiled loop only).

Usage:
    python test/cupti_overhead_harness.py
    python test/cupti_overhead_harness.py --runs 10

On Windows, run in Administrator PowerShell so PM Sampling is active.
If subprocess runs crash, use --direct (prints commands) or run manually.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

WALL_RE = re.compile(r"wall=([0-9.]+)s")
BENCH = Path(__file__).resolve().parent / "cupti_bench.py"
REPO = BENCH.parent.parent


def _extract_wall(text: str) -> Optional[float]:
    match = WALL_RE.search(text)
    if not match:
        return None
    return float(match.group(1))


def _read_wall_file(path: Path) -> Optional[float]:
    if not path.is_file():
        return None
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _run_cmd(
    cmd: List[str],
    env: dict[str, str],
    wall_file: Optional[Path],
    stdout_path: Path,
    stderr_path: Path,
) -> Tuple[Optional[float], int]:
    if wall_file is not None:
        env = env.copy()
        env["CUPTI_BENCH_WALL_FILE"] = str(wall_file)

    with open(stdout_path, "w", encoding="utf-8") as out_f, open(
        stderr_path, "w", encoding="utf-8"
    ) as err_f:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=out_f,
            stderr=err_f,
            check=False,
        )

    combined = stdout_path.read_text(encoding="utf-8", errors="replace")
    combined += stderr_path.read_text(encoding="utf-8", errors="replace")
    wall = _extract_wall(combined)
    if wall is None and wall_file is not None:
        wall = _read_wall_file(wall_file)
    return wall, proc.returncode


def run_bare(python: str, env: dict[str, str], work_dir: Path) -> Tuple[float, int]:
    work_dir.mkdir(parents=True, exist_ok=True)
    wall_file = work_dir / "bare-wall.txt"
    stdout_path = work_dir / "bare-out.txt"
    stderr_path = work_dir / "bare-err.txt"
    wall, rc = _run_cmd(
        [python, "-u", str(BENCH)],
        env,
        wall_file,
        stdout_path,
        stderr_path,
    )
    if wall is None:
        err = stderr_path.read_text(encoding="utf-8", errors="replace")
        out = stdout_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"bare run failed (rc={rc}):\n{err}\n{out}")
    return wall, rc


def run_scalene(
    python: str,
    outfile: Path,
    env: dict[str, str],
    work_dir: Path,
    index: int,
    *,
    multipass: bool = False,
) -> Tuple[Optional[float], Optional[bool], int, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    wall_file = work_dir / f"scalene-{index}-wall.txt"
    stdout_path = work_dir / f"scalene-{index}-out.txt"
    stderr_path = work_dir / f"scalene-{index}-err.txt"
    cmd = [python, "-u", "-m", "scalene", "run", "--gpu", "-o", str(outfile), str(BENCH)]
    if multipass:
        cmd.insert(-1, "--gpu-pm-multipass")
    wall, rc = _run_cmd(
        cmd,
        env,
        wall_file,
        stdout_path,
        stderr_path,
    )
    pm_active: Optional[bool] = None
    if outfile.is_file():
        try:
            profile = json.loads(outfile.read_text(encoding="utf-8"))
            pm_active = bool(profile.get("cupti_pm_sampling"))
        except (OSError, ValueError):
            pass
    err_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-500:]
    return wall, pm_active, rc, err_tail


def median_pct_overhead(bare: list[float], profiled: list[float]) -> float:
    ratios = [p / b for b, p in zip(bare, profiled) if b > 0]
    return (statistics.median(ratios) - 1.0) * 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalene CUPTI overhead harness")
    parser.add_argument("--runs", type=int, default=10, help="iterations each (default: 10)")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter (default: current)",
    )
    parser.add_argument(
        "--multipass",
        action="store_true",
        help="Profile with --gpu-pm-multipass instead of single-pass PM",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Print manual commands instead of running subprocess benchmarks",
    )
    args = parser.parse_args()

    if args.direct:
        print("Run these in Administrator PowerShell, record wall= times:\n")
        print(f"  # bare ({args.runs}x)")
        print(f"  python -u {BENCH}")
        print(f"\n  # scalene --gpu ({args.runs}x)")
        extra = " --gpu-pm-multipass" if args.multipass else ""
        print(f"  python -u -m scalene run --gpu{extra} -o overhead.json {BENCH}")
        return

    try:
        import torch  # noqa: F401
    except ImportError:
        raise SystemExit("PyTorch required for cupti_bench") from None
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for overhead test")

    python = args.python
    n = args.runs
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    bare_times: list[float] = []
    profiled_times: list[float] = []
    pm_sampling_seen = False
    failed_scalene = 0

    print(f"Repo: {REPO}")
    print(f"Python: {python}")
    print(f"Benchmark: {BENCH.name} (SIZE/ITERS from cupti_bench.py)")
    profile_label = "scalene run --gpu --gpu-pm-multipass" if args.multipass else "scalene run --gpu"
    print(f"Profiled: {profile_label}")
    print(f"Runs: {n} bare + {n} profiled")
    print("(stderr/stdout go to temp files — avoids Windows pipe crashes)\n")

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        for i in range(n):
            t, rc = run_bare(python, env, work_dir / f"bare-{i}")
            bare_times.append(t)
            note = f" rc={rc}" if rc != 0 else ""
            print(f"  bare [{i + 1}/{n}]:     wall={t:.3f}s{note}")

        for i in range(n):
            outfile = work_dir / f"overhead-{i}.json"
            wall, pm_active, rc, err_tail = run_scalene(
                python, outfile, env, work_dir, i, multipass=args.multipass
            )
            pm_note = ""
            if pm_active is True:
                pm_note = " [PM active]"
                pm_sampling_seen = True
            elif pm_active is False:
                pm_note = " [PM inactive]"
            rc_note = f" rc={rc}" if rc != 0 else ""
            if wall is not None:
                profiled_times.append(wall)
                print(f"  scalene [{i + 1}/{n}]: wall={wall:.3f}s{pm_note}{rc_note}")
            else:
                failed_scalene += 1
                print(f"  scalene [{i + 1}/{n}]: FAILED{pm_note}{rc_note}")
                if err_tail.strip():
                    print(f"    stderr tail: {err_tail.strip()[:200]}")

    if not profiled_times:
        raise SystemExit(
            "All scalene runs failed. Try in Administrator PowerShell:\n"
            "  python -u -m scalene run --gpu -o overhead.json test/cupti_bench.py\n"
            "If that works but this harness fails, report the rc= codes above."
        )

    med_bare = statistics.median(bare_times)
    med_prof = statistics.median(profiled_times)
    overhead_pct = median_pct_overhead(bare_times, profiled_times)
    med_ratio = med_prof / med_bare if med_bare > 0 else float("nan")

    print(f"\n--- Results (median of {len(bare_times)} bare, {len(profiled_times)} scalene) ---")
    print(f"  Bare wall time:     {med_bare:.3f}s")
    print(f"  Scalene --gpu wall: {med_prof:.3f}s")
    print(f"  Slowdown ratio:     {med_ratio:.4f}x")
    print(f"  Overhead:           {overhead_pct:+.1f}%")
    print(f"  PM interval:        2 ms GPU-time (scalene_cupti_pm_sampling.cpp)")
    if failed_scalene:
        print(f"  Failed scalene runs: {failed_scalene}/{n}")
    if not pm_sampling_seen:
        print(
            "\n  WARNING: cupti_pm_sampling was false on all successful runs.\n"
            "  Re-run in Administrator PowerShell for full CUPTI+PM overhead."
        )
    else:
        print("\n  PM Sampling was active on at least one profiled run.")


if __name__ == "__main__":
    main()
