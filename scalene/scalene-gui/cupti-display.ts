/** CUPTI per-line display helpers (mirrors scalene_gpu_bottleneck.py). */

export interface CuptiLineFields {
  n_gpu_kernel_time_sec?: number;
  n_gpu_arithmetic_intensity?: number;
  n_gpu_ai_source?: string;
  n_gpu_dram_bw_pct?: number;
  n_gpu_flops_pct?: number;
  n_gpu_tensor_core_pct?: number;
  n_gpu_tensor_core_underutilized?: boolean;
  gpu_bottleneck?: string;
  gpu_counter_precision?: string;
}

export const CUPTI_AI_EXACT_HINT =
  "Exact hardware counters (sass op / byte ratio or validated range profiling).";
export const CUPTI_AI_ESTIMATED_HINT =
  "Estimated AI from PM throughput % and device peaks (not exact op/byte ratio).";
export const CUPTI_AI_COUNTERS_HINT =
  "AI from hardware sass op counters and bytes moved.";
export const CUPTI_AI_INST_PROXY_HINT =
  "Instruction-count proxy only (not FLOPs). Prefer multipass roofline AI (~) for conv/attention.";
export const CUPTI_AI_SASS_STATIC_HINT =
  "Hybrid AI: static SASS FLOP estimate divided by measured DRAM bytes.";
export const CUPTI_TC_UNDERUTIL_HINT =
  "Tensor cores appear underutilized (low TC% while SM/compute throughput is high). " +
  "Consider FP16/BF16/TF32 or library kernels that use HMMA/WMMA.";
export const CUPTI_PM_SAMPLED_HINT =
  "Sampled PM counters (directional; use --gpu-pm-precise for exact metrics on this line).";
export const CUPTI_EXACT_ROW_HINT =
  "Exact hardware counters from range profiling (--gpu-pm-precise on this line).";

export function isGpuExactCounterLine(line: CuptiLineFields): boolean {
  return line.gpu_counter_precision === "exact";
}

const BOTTLENECK_SHORT: Record<string, string> = {
  sync: "sync",
  launch: "launch",
  occupancy: "occ",
  memory: "mem",
  compute: "cmp",
};

/** Shown when kernels ran but a PM column has no data (mirrors Python). */
export const CUPTI_PM_MISSING_MARKER = "*";
export const CUPTI_PM_MISSING_HINT =
  "GPU kernels ran on this line but this PM metric was not collected " +
  "(PM disabled with --no-gpu-pm, insufficient samples, missing privileges, " +
  "or not selected in this profiling run).";
export const CUPTI_BOUND_UNCERTAIN_HINT =
  "Bound left blank: estimated roofline AI with occupancy-as-FLOP% proxy only. " +
  "Use --gpu-pm-precise on this line or check SM elapsed throughput in multipass.";

export function formatGpuBottleneck(label: string): string {
  return BOTTLENECK_SHORT[label] ?? "";
}

export function isPmMissingMarker(value: string): boolean {
  return value === CUPTI_PM_MISSING_MARKER;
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

function formatPmThroughputPct(pct: number, kernelSec: number): string {
  if (pct > 0) {
    if (pct >= 10) {
      return pct.toFixed(0);
    }
    return pct.toFixed(1);
  }
  if (kernelSec > 0) {
    return CUPTI_PM_MISSING_MARKER;
  }
  return "";
}

export function hasCuptiLineData(line: CuptiLineFields): boolean {
  const kernelSec = line.n_gpu_kernel_time_sec ?? 0;
  return (
    kernelSec > 0 ||
    Boolean(line.gpu_bottleneck) ||
    (line.n_gpu_dram_bw_pct ?? 0) > 0 ||
    (line.n_gpu_flops_pct ?? 0) > 0 ||
    (line.n_gpu_arithmetic_intensity ?? 0) > 0
  );
}

export function aiPrecisionSuffix(line: CuptiLineFields): string {
  const ai = line.n_gpu_arithmetic_intensity ?? 0;
  if (ai <= 0) {
    return "";
  }
  if (line.n_gpu_ai_source === "inst_instruction_proxy") {
    return "~";
  }
  if (line.n_gpu_ai_source === "sass_static") {
    return "‡";
  }
  if (line.gpu_counter_precision === "exact") {
    return "†";
  }
  if (line.n_gpu_ai_source === "estimated_roofline") {
    return "~";
  }
  if (line.n_gpu_ai_source === "counters") {
    return "†";
  }
  return "";
}

export function aiPrecisionTitle(line: CuptiLineFields): string {
  const ai = line.n_gpu_arithmetic_intensity ?? 0;
  if (ai <= 0) {
    return "";
  }
  if (line.n_gpu_ai_source === "inst_instruction_proxy") {
    return CUPTI_AI_INST_PROXY_HINT;
  }
  if (line.n_gpu_ai_source === "sass_static") {
    return CUPTI_AI_SASS_STATIC_HINT;
  }
  if (line.gpu_counter_precision === "exact" || line.n_gpu_ai_source === "counters") {
    return CUPTI_AI_COUNTERS_HINT;
  }
  if (line.n_gpu_ai_source === "estimated_roofline") {
    return CUPTI_AI_ESTIMATED_HINT;
  }
  return CUPTI_PM_SAMPLED_HINT;
}

export function cuptiLineDisplayFields(
  line: CuptiLineFields
): [string, string, string, string, string] {
  const kernelSec = line.n_gpu_kernel_time_sec ?? 0;
  const kernelMs = formatGpuKernelTimeMs(kernelSec);
  const bw = formatPmThroughputPct(line.n_gpu_dram_bw_pct ?? 0, kernelSec);
  const flops = formatPmThroughputPct(line.n_gpu_flops_pct ?? 0, kernelSec);
  const ai = line.n_gpu_arithmetic_intensity ?? 0;
  let aiStr = "";
  if (ai > 0) {
    aiStr = ai.toFixed(1) + aiPrecisionSuffix(line);
  } else if (kernelSec > 0) {
    aiStr = CUPTI_PM_MISSING_MARKER;
  }
  const bound = formatGpuBottleneck(line.gpu_bottleneck ?? "");
  return [kernelMs, bw, flops, aiStr, bound];
}

export function boundColumnTitle(line: CuptiLineFields): string {
  const bound = formatGpuBottleneck(line.gpu_bottleneck ?? "");
  if (bound) {
    return bound;
  }
  const kernelSec = line.n_gpu_kernel_time_sec ?? 0;
  const aiSrc = line.n_gpu_ai_source ?? "";
  if (kernelSec > 0 && !bound && aiSrc === "estimated_roofline") {
    return CUPTI_BOUND_UNCERTAIN_HINT;
  }
  return "";
}

export function cuptiOptimizationInsights(line: CuptiLineFields): string[] {
  const insights: string[] = [];
  const kernelMs = formatGpuKernelTimeMs(line.n_gpu_kernel_time_sec ?? 0);
  if (kernelMs) {
    insights.push(`- GPU kernel time (CUPTI): ${kernelMs}ms\n`);
  }
  const [, bw, flops, aiStr, bound] = cuptiLineDisplayFields(line);
  if (bw && !isPmMissingMarker(bw)) {
    insights.push(`- GPU DRAM bandwidth (% of peak): ${bw}\n`);
  }
  if (flops && !isPmMissingMarker(flops)) {
    insights.push(`- GPU compute throughput (% of peak): ${flops}\n`);
  }
  const tcPct = line.n_gpu_tensor_core_pct ?? 0;
  if (tcPct > 0) {
    insights.push(`- GPU tensor-core throughput (% of peak): ${tcPct.toFixed(1)}\n`);
  }
  if (line.n_gpu_tensor_core_underutilized) {
    insights.push(`- Tensor cores: ${CUPTI_TC_UNDERUTIL_HINT}\n`);
  }
  if (aiStr && !isPmMissingMarker(aiStr)) {
    const aiNote =
      line.gpu_counter_precision === "exact" || line.n_gpu_ai_source === "counters"
        ? " (sass op / byte counters)"
        : line.n_gpu_ai_source === "sass_static"
          ? " (static SASS FLOPs / measured DRAM bytes)"
        : line.n_gpu_ai_source === "inst_instruction_proxy"
          ? " (instruction proxy; not FLOPs — use multipass ~ for conv)"
          : line.n_gpu_ai_source === "estimated_roofline"
            ? " (estimated from PM throughput and device peaks)"
            : "";
    insights.push(`- GPU arithmetic intensity: ${aiStr} FLOP/byte${aiNote}\n`);
  }
  if (line.gpu_counter_precision === "exact") {
    insights.push("- GPU counter precision: exact (range profiling on this line)\n");
  }
  if (bound) {
    insights.push(`- GPU bottleneck: ${bound}\n`);
  } else if ((line.n_gpu_kernel_time_sec ?? 0) > 0 && line.n_gpu_ai_source === "estimated_roofline") {
    insights.push(`- GPU bottleneck: (uncertain) ${CUPTI_BOUND_UNCERTAIN_HINT}\n`);
  }
  return insights;
}
