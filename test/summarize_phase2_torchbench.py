"""Summarize Phase 2 TorchBench-style integration profiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parent.parent
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))

from cupti_validation_grades import grade_hot_line  # noqa: E402

WORKLOAD_DIR = "cupti_torchbench"

CASES = [
    {
        "name": "resnet50",
        "script": "resnet50_infer.py",
        "json_default": "resnet50.json",
        "json_mp": "resnet50-mp.json",
        "min_kernel_ms": 100.0,
    },
    {
        "name": "mobilenet",
        "script": "mobilenet_infer.py",
        "json_default": "mobilenet.json",
        "json_mp": "mobilenet-mp.json",
        "min_kernel_ms": 50.0,
    },
    {
        "name": "vit",
        "script": "vit_infer.py",
        "json_default": "vit.json",
        "json_mp": "vit-mp.json",
        "min_kernel_ms": 80.0,
    },
    {
        "name": "alexnet",
        "script": "alexnet_infer.py",
        "json_default": "alexnet.json",
        "json_mp": "alexnet-mp.json",
        "min_kernel_ms": 30.0,
    },
    {
        "name": "resnet50_train",
        "script": "resnet50_train.py",
        "json_default": "resnet50_train.json",
        "json_mp": "resnet50_train-mp.json",
        "min_kernel_ms": 80.0,
    },
    {
        "name": "transformer",
        "script": "transformer_infer.py",
        "json_default": "transformer.json",
        "json_mp": "transformer-mp.json",
        "min_kernel_ms": 50.0,
    },
]


def _find_script_file(profile: dict[str, Any], script: str) -> Optional[str]:
    for key in profile.get("files", {}):
        norm = key.replace("\\", "/")
        if norm.endswith(f"{WORKLOAD_DIR}/{script}") or norm.endswith(script):
            return key
    return None


def _lines_in_script(profile: dict[str, Any], fname: str) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for entry in profile["files"][fname].get("lines", []):
        kt = float(entry.get("n_gpu_kernel_time_sec", 0) or 0)
        if kt > 0.0:
            out.append((int(entry.get("lineno", -1)), entry))
    return sorted(out, key=lambda x: -float(x[1].get("n_gpu_kernel_time_sec", 0) or 0))


def _summarize_one(
    path: Path,
    *,
    script: str,
    min_kernel_ms: float,
    require_pm: bool,
    label: str,
) -> tuple[str, list[str]]:
    issues: list[str] = []
    if not path.is_file():
        return "MISSING", [f"profile not found: {path.name}"]

    profile = json.loads(path.read_text(encoding="utf-8"))
    if not profile.get("cupti_gpu"):
        return "FAIL", ["cupti_gpu is false"]

    fname = _find_script_file(profile, script)
    if fname is None:
        return "FAIL", [f"workload script {script!r} not in profile"]

    ranked = _lines_in_script(profile, fname)
    if not ranked:
        return "FAIL", ["no GPU kernel time on workload script lines"]

    hot_lineno, hot_line = ranked[0]
    kms = float(hot_line.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
    if kms < min_kernel_ms:
        issues.append(f"top line GPU ms {kms:.0f} < {min_kernel_ms:.0f} (increase ITERS?)")

    # Hot line should be user code, not imports-only (lineno > 10 is a soft guard).
    if hot_lineno < 15:
        issues.append(f"top GPU line {hot_lineno} looks early (imports/warmup?)")

    gpu_pm_mode = str(profile.get("gpu_pm_mode", "") or "")
    grade = grade_hot_line(
        profile=profile,
        hot_line=hot_line,
        validation_issues=[],
        require_pm=require_pm,
        gpu_pm_mode=gpu_pm_mode or None,
        min_kernel_ms=min_kernel_ms * 0.5,
    )

    bw = float(hot_line.get("n_gpu_dram_bw_pct", 0) or 0)
    flop = float(hot_line.get("n_gpu_flops_pct", 0) or 0)
    bound = str(hot_line.get("gpu_bottleneck", "") or "")
    ai = float(hot_line.get("n_gpu_arithmetic_intensity", 0) or 0)
    ai_src = str(hot_line.get("n_gpu_ai_source", "") or "")

    hot_kt = kms / 1000.0
    detail = (
        f"line {hot_lineno}: GPUms={kms:.0f} BW%={bw:.1f} FLOP%={flop:.1f} "
        f"AI={ai:.2f} ({ai_src}) bound={bound!r} grade={grade.grade}"
    )

    # Function rollup: check the function that contains the hot line (not e.g. main()).
    fn_issues: list[str] = []
    hot_fn_start = int(hot_line.get("start_function_line", 0) or 0)
    for fn in profile["files"][fname].get("functions", []):
        fn_lineno = int(fn.get("lineno", -1))
        if hot_fn_start > 0 and fn_lineno != hot_fn_start:
            continue
        if hot_fn_start <= 0 and fn.get("line") != hot_line.get("line"):
            continue
        fn_kt = float(fn.get("n_gpu_kernel_time_sec", 0) or 0)
        if fn_kt <= hot_kt * 0.5:
            continue
        fn_ai = float(fn.get("n_gpu_arithmetic_intensity", 0) or 0)
        if ai > 0.0 and fn_ai <= 0.0:
            fn_issues.append(
                f"function {fn.get('line', '')!r} @ line {fn_lineno}: "
                f"AI missing but hot line has AI (rollup bug)"
            )
        break
    if fn_issues:
        issues.extend(fn_issues)

    if grade.grade == "F":
        return "FAIL", issues + grade.reasons + [detail]
    if issues or grade.grade == "C":
        return "PARTIAL", issues + grade.reasons + [detail]
    if grade.grade in ("A", "B"):
        return "PASS", [detail]
    return "PARTIAL", issues + grade.reasons + [detail]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Phase 2 TorchBench profiles")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--tier",
        choices=("default", "multipass", "both"),
        default="both",
        help="Which profile tier to summarize (default: both)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="only summarize models listed in out-dir/summarize_cases.txt (written by phase2 -Quick)",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    cases = CASES
    manifest = out_dir / "summarize_cases.txt"
    if args.quick and manifest.is_file():
        names = {n.strip() for n in manifest.read_text(encoding="ascii").split(",") if n.strip()}
        cases = [c for c in CASES if c["name"] in names]
        print(f"Phase 2 TorchBench summary (quick: {', '.join(names)}): {out_dir}\n")
    else:
        if args.quick:
            print(
                "Note: no summarize_cases.txt; summarizing all cases "
                "(stale JSON for unprofiled models may appear).\n"
            )
        print(f"Phase 2 TorchBench summary: {out_dir}\n")
    failures = 0
    for case in cases:
        name = case["name"]
        print(f"--- {name} ---")
        tiers: list[tuple[str, str, bool]] = []
        if args.tier in ("default", "both"):
            tiers.append(("default", case["json_default"], False))
        if args.tier in ("multipass", "both"):
            tiers.append(("multipass", case["json_mp"], True))

        for tier_label, json_name, require_pm in tiers:
            path = out_dir / json_name
            status, messages = _summarize_one(
                path,
                script=case["script"],
                min_kernel_ms=case["min_kernel_ms"],
                require_pm=require_pm,
                label=f"{name}/{tier_label}",
            )
            print(f"  [{status}] {tier_label} ({json_name})")
            for msg in messages:
                print(f"         {msg}")
            if status in ("FAIL", "MISSING"):
                failures += 1
        print()

    if failures:
        print(f"Result: {failures} tier(s) need review")
        sys.exit(1)
    print("Result: Phase 2 PASS or PARTIAL on all tiers (usability / attribution check)")


if __name__ == "__main__":
    main()
