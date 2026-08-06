"""Validate CUPTI fields in a Scalene JSON profile (for E2E checks)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python test/e2e_validate_profile.py profile.json [label]")

    path = Path(sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else path.stem
    data = json.loads(path.read_text(encoding="utf-8"))

    lines_with_kernel = []
    for fname, fdata in data.get("files", {}).items():
        for line in fdata.get("lines", []):
            kt = float(line.get("n_gpu_kernel_time_sec", 0) or 0)
            if kt > 0:
                lines_with_kernel.append((fname, line.get("lineno"), kt, line))

    print(f"=== {label} ===")
    print(f"  cupti_gpu:        {data.get('cupti_gpu')}")
    print(f"  cupti_pm_sampling: {data.get('cupti_pm_sampling')}")
    print(f"  gpu_pm_mode:      {data.get('gpu_pm_mode', '(missing)')}")
    print(f"  elapsed_sec:      {data.get('elapsed_time_sec')}")
    print(f"  lines w/ kernel:  {len(lines_with_kernel)}")

    for fname, lineno, kt, line in sorted(lines_with_kernel, key=lambda x: -x[2])[:5]:
        bw = line.get("n_gpu_dram_bw_pct", 0)
        flop = line.get("n_gpu_flops_pct", 0)
        ai = line.get("n_gpu_arithmetic_intensity", 0)
        ai_src = line.get("n_gpu_ai_source", "")
        bound = line.get("gpu_bottleneck", "")
        prec = line.get("gpu_counter_precision", "")
        print(
            f"  line {lineno}: kernel={kt*1000:.1f}ms "
            f"BW%={bw} FLOP%={flop} AI={ai} src={ai_src!r} "
            f"bound={bound!r} prec={prec!r}"
        )

    pm_mode = data.get("gpu_pm_mode", "")
    pm_on = data.get("cupti_pm_sampling")
    range_on = data.get("cupti_range_profiling")
    top = sorted(lines_with_kernel, key=lambda x: -x[2])
    if (pm_on or range_on) and top:
        _fname, _lineno, _kt, top_line = top[0]
        flop = float(top_line.get("n_gpu_flops_pct", 0) or 0)
        ai = float(top_line.get("n_gpu_arithmetic_intensity", 0) or 0)
        ai_src = str(top_line.get("n_gpu_ai_source", "") or "")
        if pm_mode == "range" and ai <= 0.0:
            print(
                "  WARNING: range profiling but AI missing on hottest line "
                "(bytes/FFMA replay passes may have failed on this GPU)"
            )
        elif pm_mode == "range" and ai_src == "counters" and ai > 0.0:
            print(f"  OK: range exact AI={ai:.2f} from sass/byte counters")
        elif pm_mode == "range" and ai_src == "inst_instruction_proxy" and ai > 0.0:
            print(
                f"  NOTE: range AI={ai:.2f} is inst_executed proxy (not FLOPs); "
                "use multipass ~ for conv/attention"
            )
        elif pm_mode == "multipass" and ai <= 0.0:
            print(
                "  WARNING: multipass but AI missing on hottest line "
                "(check peak DRAM/FP32; estimated AI uses ridge × compute%/BW%)"
            )
        elif pm_mode == "multipass" and flop <= 0.0:
            print(
                "  WARNING: multipass but FLOP% missing on hottest line "
                "(FLOP pass uses SM throughput then occupancy proxy)"
            )
        elif pm_mode == "sampled" and flop <= 0.0 and ai <= 0.0:
            print(
                "  NOTE: single-pass PM on Ada shows BW% OR FLOP%/AI; use "
                "--gpu-pm-multipass for full columns"
            )

    if not lines_with_kernel and data.get("cupti_gpu"):
        print("  WARNING: cupti_gpu true but no line kernel time")
        sys.exit(1)
    if data.get("cupti_gpu") is False and lines_with_kernel:
        print("  WARNING: kernel time present but cupti_gpu false")
        sys.exit(1)


if __name__ == "__main__":
    main()
