/** CUPTI per-line display helpers (mirrors scalene_gpu_bottleneck.py). */

export interface CuptiLineFields {
  n_gpu_kernel_time_sec?: number;
  n_gpu_arithmetic_intensity?: number;
  n_gpu_dram_bw_pct?: number;
  n_gpu_flops_pct?: number;
  gpu_bottleneck?: string;
}

const BOTTLENECK_SHORT: Record<string, string> = {
  sync: "sync",
  launch: "launch",
  occupancy: "occ",
  memory: "mem",
  compute: "cmp",
};

export function formatGpuBottleneck(label: string): string {
  return BOTTLENECK_SHORT[label] ?? "";
}

/** Activity-API kernel time; shown even when PM counters are missing. */
export function formatGpuKernelTimeMs(kernelSec: number): string {
  if (kernelSec <= 0) {
    return "";
  }
  const ms = kernelSec * 1000.0;
  if (ms >= 100) {
    return ms.toFixed(0);
  }
  if (ms >= 10) {
    return ms.toFixed(1);
  }
  if (ms >= 1) {
    return ms.toFixed(2);
  }
  return ms.toFixed(3);
}

export function hasCuptiLineData(line: CuptiLineFields): boolean {
  return (
    (line.n_gpu_kernel_time_sec ?? 0) > 0 ||
    Boolean(line.gpu_bottleneck) ||
    (line.n_gpu_dram_bw_pct ?? 0) >= 1 ||
    (line.n_gpu_flops_pct ?? 0) >= 1
  );
}

export function cuptiLineDisplayFields(
  line: CuptiLineFields
): [string, string, string, string] {
  const kernelMs = formatGpuKernelTimeMs(line.n_gpu_kernel_time_sec ?? 0);
  const bw = line.n_gpu_dram_bw_pct ?? 0;
  const flops = line.n_gpu_flops_pct ?? 0;
  const util = bw < 1 && flops < 1 ? "" : `${Math.round(bw)}/${Math.round(flops)}`;
  const ai = line.n_gpu_arithmetic_intensity ?? 0;
  const aiStr = ai <= 0 ? "" : ai.toFixed(1);
  const bound = formatGpuBottleneck(line.gpu_bottleneck ?? "");
  return [kernelMs, util, aiStr, bound];
}

export function cuptiOptimizationInsights(line: CuptiLineFields): string[] {
  const insights: string[] = [];
  const kernelMs = formatGpuKernelTimeMs(line.n_gpu_kernel_time_sec ?? 0);
  if (kernelMs) {
    insights.push(`- GPU kernel time (CUPTI): ${kernelMs}ms\n`);
  }
  const [, util, aiStr, bound] = cuptiLineDisplayFields(line);
  if (util) {
    insights.push(`- GPU DRAM/compute utilization (BW%/FLOPS%): ${util}\n`);
  }
  if (aiStr) {
    insights.push(`- GPU arithmetic intensity: ${aiStr} FLOP/byte\n`);
  }
  if (bound) {
    insights.push(`- GPU bottleneck: ${bound}\n`);
  }
  return insights;
}
