"""Summarize Phase 3 range (expert roofline) profiles.

Validates line attribution, exact-counter targeting, and range-tier grades on
synthetic GEMM and TorchBench workloads. Range mode is opt-in and not subject to
the ~20%% PM sampling overhead budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))

from cupti_validation_grades import grade_hot_line  # noqa: E402

WORKLOAD_DIR = "cupti_torchbench"

CASES = [
    {
        "name": "gemm",
        "script": "cupti_bench.py",
        "workload_dir": "",
        "expected_hot_line": 37,
        "json_mp": "gemm-mp.json",
        "json_range": "gemm-range.json",
        "min_kernel_ms": 400.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
    {
        "name": "resnet50",
        "script": "resnet50_infer.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 33,
        "json_mp": "resnet50-mp.json",
        "json_range": "resnet50-range.json",
        "min_kernel_ms": 100.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
    {
        "name": "mobilenet",
        "script": "mobilenet_infer.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 31,
        "json_mp": "mobilenet-mp.json",
        "json_range": "mobilenet-range.json",
        "min_kernel_ms": 50.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
    {
        "name": "vit",
        "script": "vit_infer.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 31,
        "json_mp": "vit-mp.json",
        "json_range": "vit-range.json",
        "min_kernel_ms": 80.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
    {
        "name": "alexnet",
        "script": "alexnet_infer.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 31,
        "json_mp": "alexnet-mp.json",
        "json_range": "alexnet-range.json",
        "min_kernel_ms": 30.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
    {
        "name": "resnet50_train",
        "script": "resnet50_train.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 42,
        "json_mp": "resnet50_train-mp.json",
        "json_range": "resnet50_train-range.json",
        "min_kernel_ms": 80.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": False,
    },
    {
        "name": "transformer",
        "script": "transformer_infer.py",
        "workload_dir": WORKLOAD_DIR,
        "expected_hot_line": 40,
        "json_mp": "transformer-mp.json",
        "json_range": "transformer-range.json",
        "min_kernel_ms": 50.0,
        "expect_bound_in": ("memory", "compute", ""),
        "attribution_strict": True,
    },
]


def _find_script_file(profile: dict[str, Any], script: str, workload_dir: str) -> Optional[str]:
    for key in profile.get("files", {}):
        norm = key.replace("\\", "/")
        if workload_dir:
            if norm.endswith(f"{workload_dir}/{script}") or norm.endswith(script):
                return key
        elif norm.endswith(script):
            return key
    return None


def _line_entry(
    profile: dict[str, Any], fname: str, lineno: int
) -> dict[str, Any]:
    for entry in profile["files"][fname].get("lines", []):
        if int(entry.get("lineno", -1)) == lineno:
            return entry
    return {}


def _top_gpu_line(profile: dict[str, Any], fname: str) -> tuple[int, dict[str, Any]]:
    ranked: list[tuple[int, dict[str, Any]]] = []
    for entry in profile["files"][fname].get("lines", []):
        kt = float(entry.get("n_gpu_kernel_time_sec", 0) or 0)
        if kt > 0.0:
            ranked.append((int(entry.get("lineno", -1)), entry))
    if not ranked:
        return -1, {}
    ranked.sort(key=lambda x: -float(x[1].get("n_gpu_kernel_time_sec", 0) or 0))
    return ranked[0]


def _exact_precision_leaks(
    profile: dict[str, Any], fname: str, allowed_lines: set[int]
) -> list[str]:
    leaks: list[str] = []
    for entry in profile["files"][fname].get("lines", []):
        lineno = int(entry.get("lineno", -1))
        if lineno in allowed_lines:
            continue
        kt = float(entry.get("n_gpu_kernel_time_sec", 0) or 0)
        if kt <= 0.0:
            continue
        if str(entry.get("gpu_counter_precision", "") or "") == "exact":
            leaks.append(f"line {lineno} has gpu_counter_precision=exact (leak)")
    return leaks


def _summarize_range(
    path: Path,
    *,
    case: dict[str, Any],
    mp_path: Optional[Path],
) -> tuple[str, list[str]]:
    issues: list[str] = []
    if not path.is_file():
        return "MISSING", [f"range profile not found: {path.name}"]

    profile = json.loads(path.read_text(encoding="utf-8"))
    if not profile.get("cupti_gpu"):
        return "FAIL", ["cupti_gpu is false"]
    if not profile.get("cupti_range_profiling"):
        return "FAIL", ["cupti_range_profiling is false (admin / perf counters?)"]
    if str(profile.get("gpu_pm_mode", "") or "") != "range":
        return "FAIL", [f"gpu_pm_mode={profile.get('gpu_pm_mode')!r} expected 'range'"]

    fname = _find_script_file(profile, case["script"], case["workload_dir"])
    if fname is None:
        return "FAIL", [f"workload script {case['script']!r} not in profile"]

    expected = int(case["expected_hot_line"])
    hot_line = _line_entry(profile, fname, expected)
    if not hot_line:
        return "FAIL", [f"expected hot line {expected} missing from profile"]

    top_lineno, top_line = _top_gpu_line(profile, fname)
    if case["attribution_strict"] and top_lineno != expected:
        issues.append(
            f"attribution: top GPU line {top_lineno} != expected {expected}"
        )
    elif not case["attribution_strict"] and top_lineno != expected:
        issues.append(
            f"attribution note: top GPU line {top_lineno} (expected {expected} for range target)"
        )

    precision = str(hot_line.get("gpu_counter_precision", "") or "")

    leaks = _exact_precision_leaks(profile, fname, {expected})
    issues.extend(leaks)

    kms = float(hot_line.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
    if kms < float(case["min_kernel_ms"]):
        issues.append(
            f"line {expected} GPU ms {kms:.0f} < {case['min_kernel_ms']:.0f}"
        )

    if mp_path is not None and mp_path.is_file():
        mp_profile = json.loads(mp_path.read_text(encoding="utf-8"))
        mp_fname = _find_script_file(mp_profile, case["script"], case["workload_dir"])
        if mp_fname is not None:
            mp_line = _line_entry(mp_profile, mp_fname, expected)
            mp_kms = float(mp_line.get("n_gpu_kernel_time_sec", 0) or 0) * 1000.0
            if mp_kms > 0.0:
                ratio = kms / mp_kms
                if ratio < 0.75 or ratio > 1.35:
                    issues.append(
                        f"GPU ms vs multipass: range {kms:.0f} vs mp {mp_kms:.0f} "
                        f"(ratio {ratio:.2f})"
                    )

    grade = grade_hot_line(
        profile=profile,
        hot_line=hot_line,
        validation_issues=[],
        require_pm=True,
        gpu_pm_mode="range",
        expected_bound=tuple(case["expect_bound_in"]),
        min_kernel_ms=float(case["min_kernel_ms"]) * 0.5,
    )

    bw = float(hot_line.get("n_gpu_dram_bw_pct", 0) or 0)
    flop = float(hot_line.get("n_gpu_flops_pct", 0) or 0)
    bound = str(hot_line.get("gpu_bottleneck", "") or "")
    ai = float(hot_line.get("n_gpu_arithmetic_intensity", 0) or 0)
    ai_src = str(hot_line.get("n_gpu_ai_source", "") or "")

    detail = (
        f"line {expected}: GPUms={kms:.0f} BW%={bw:.1f} FLOP%={flop:.1f} "
        f"AI={ai:.2f} ({ai_src}) bound={bound!r} grade={grade.grade} "
        f"trust(ai={grade.trust_ai}, bound={grade.trust_bound})"
    )

    if grade.grade == "F":
        return "FAIL", issues + grade.reasons + [detail]
    if bound == "" and ai_src == "inst_instruction_proxy":
        issues.append(
            "bound empty: inst/byte AI cannot drive mem/cmp; "
            "use SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND=1 or ncu"
        )
    if issues or grade.grade == "C":
        return "PARTIAL", issues + grade.reasons + [detail]
    if grade.grade == "A":
        return "PASS", [detail] + ([msg for msg in grade.reasons if msg] or [])
    if grade.grade == "B":
        return "PASS", grade.reasons + [detail] + ([msg for msg in grade.reasons if msg] or [])
    return "PARTIAL", issues + grade.reasons + [detail]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Phase 3 range profiles")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="only cases listed in out-dir/summarize_cases.txt",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    cases = CASES
    manifest = out_dir / "summarize_cases.txt"
    if args.quick and manifest.is_file():
        names = {n.strip() for n in manifest.read_text(encoding="ascii").split(",") if n.strip()}
        cases = [c for c in CASES if c["name"] in names]
        print(f"Phase 3 range summary (quick: {', '.join(names)}): {out_dir}\n")
    else:
        print(f"Phase 3 range summary: {out_dir}\n")

    failures = 0
    for case in cases:
        name = case["name"]
        range_path = out_dir / case["json_range"]
        mp_path = out_dir / case["json_mp"]
        status, messages = _summarize_range(
            range_path,
            case=case,
            mp_path=mp_path if mp_path.is_file() else None,
        )
        print(f"--- {name} ---")
        print(f"  [{status}] range ({case['json_range']})")
        for msg in messages:
            print(f"         {msg}")
        if status in ("FAIL", "MISSING"):
            failures += 1
        print()

    if failures:
        print(f"Result: {failures} range case(s) need review")
        sys.exit(1)
    print("Result: Phase 3 PASS or PARTIAL on all range cases (attribution + expert tier)")


if __name__ == "__main__":
    main()
