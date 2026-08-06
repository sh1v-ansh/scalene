"""Repeatability stats from Scalene GPU profiles."""
import argparse, json, statistics, sys
from pathlib import Path

def hot_line(profile, suffix=None):
    best = None
    for fname, fdata in profile.get("files", {}).items():
        if suffix and suffix not in fname.replace("\\", "/"):
            continue
        for line in fdata.get("lines", []):
            kt = float(line.get("n_gpu_kernel_time_sec") or 0)
            if kt <= 0:
                continue
            rec = (fname, int(line["lineno"]), kt, line)
            if best is None or kt > best[2]:
                best = rec
    return best

def cov(values):
    if len(values) < 2:
        return 0.0
    m = statistics.mean(values)
    if m == 0:
        return 0.0
    return 100.0 * statistics.stdev(values) / m

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--glob", required=True, help="e.g. C:/Temp/lab/rep-gemm-*.json")
    p.add_argument("--suffix", default="")
    args = p.parse_args()
    paths = sorted(Path(".").glob(args.glob)) if "*" not in args.glob else sorted(map(Path, __import__("glob").glob(args.glob)))
    if not paths:
        sys.exit(f"no files: {args.glob}")
    kms, bw, flop, ai, lines = [], [], [], [], []
    for path in paths:
        prof = json.loads(path.read_text(encoding="utf-8"))
        hit = hot_line(prof, args.suffix or None)
        if not hit:
            continue
        _, lineno, kt, line = hit
        lines.append(lineno)
        kms.append(kt * 1000)
        bw.append(float(line.get("n_gpu_dram_bw_pct") or 0))
        flop.append(float(line.get("n_gpu_flops_pct") or 0))
        ai.append(float(line.get("n_gpu_arithmetic_intensity") or 0))
    print(f"runs={len(kms)} hot_line={statistics.mode(lines) if lines else '?'}")
    for name, vals in [("GPUms", kms), ("BW%", bw), ("FLOP%", flop), ("AI", ai)]:
        if not vals or max(vals) == 0:
            print(f"  {name}: (missing)")
            continue
        print(f"  {name}: mean={statistics.mean(vals):.2f}  stdev={statistics.stdev(vals):.2f}  CoV={cov(vals):.1f}%")
if __name__ == "__main__":
    main()
