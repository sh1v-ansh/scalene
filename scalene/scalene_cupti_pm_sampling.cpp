// CUPTI PM Sampling: periodic hardware counter collection and evaluation.
//
// PM Sampling is device-wide and time-sliced, so counter values attributed to a
// specific kernel are approximate when multiple kernels overlap a sampling
// window. We match each kernel's Activity start/end timestamps against PM sample
// windows and scale each sample's contribution by the fraction of overlap.

#include "scalene_cupti_pm_sampling.hpp"

#include <cupti.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace scalene_cupti_pm {
namespace {

std::atomic<bool> g_pm_start_failed{false};

// 2 ms GPU-time interval on GA10x+ keeps PM overhead in Scalene's ~10–20% budget.
constexpr uint64_t kSamplingIntervalGpuTimeNs = 2'000'000;
// Volta/Turing/GA100: SYSCLK interval (~2 ms at ~1 GHz).
constexpr uint64_t kSamplingIntervalSysclkCycles = 2'000'000;
constexpr uint64_t kHardwareBufferSize = 32 * 1024 * 1024;
constexpr uint32_t kMaxPmSamples = 4096;

bool supports_gpu_time_trigger(int device_index) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device_index) != cudaSuccess) {
    return false;
  }
  // GPU_TIME_INTERVAL is GA10x (8.6+) and newer; see cupti_pmsampling.h.
  return prop.major > 8 || (prop.major == 8 && prop.minor >= 6);
}

struct SampleMetrics {
  uint64_t start_ns;
  uint64_t end_ns;
  std::unordered_map<std::string, double> values;
};

struct ArchivedPassBatch {
  int64_t timestamp_offset = 0;
  bool offset_calibrated = false;
  uint64_t activity_min_ns = 0;
  uint64_t activity_max_ns = 0;
  std::vector<SampleMetrics> samples;
};

std::atomic<bool> g_active{false};

CUpti_PmSampling_Object *g_pm_sampler = nullptr;
CUpti_Profiler_Host_Object *g_host_object = nullptr;

std::string g_chip_name;
std::vector<uint8_t> g_config_image;
std::vector<uint8_t> g_counter_data_image;
std::vector<uint8_t> g_counter_availability_image;
std::vector<const char *> g_metric_names;
std::vector<std::string> g_metric_storage;
// CUPTI metric name may differ by chip; Python always sees canonical keys below.
std::vector<std::string> g_metric_canonical;

struct MetricSlot {
  const char *canonical;
  const char *const *candidates;
  bool all_candidates;  // true: add every candidate that fits (e.g. dram read+write)
};

// PM hardware exposes limited counter slots; prioritize BW/F display metrics first.
const char *kDramBwCandidates[] = {
    "dram__throughput.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    nullptr,
};
const char *kSmThroughputCandidates[] = {
    "sm__throughput.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    nullptr,
};
const char *kDramBytesCandidates[] = {
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    nullptr,
};
const char *kFfmaCandidates[] = {
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum",
    nullptr,
};
const char *kTensorCoreCandidates[] = {
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_active",
    nullptr,
};
const char *kOccupancyCandidates[] = {
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    nullptr,
};
const char *kFp32OnlyCandidates[] = {
    "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum",
    nullptr,
};
const char *kSyncStallCandidates[] = {
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    nullptr,
};

const MetricSlot kMetricSlots[] = {
    // Counter-limited GPUs (e.g. RTX 40xx) usually fit one counter group;
    // prefer throughput % for BW/F columns.
    {"dram__throughput.avg.pct_of_peak_sustained_active", kDramBwCandidates,
     false},
    {"sm__throughput.avg.pct_of_peak_sustained_active", kSmThroughputCandidates,
     false},
    {"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
     kTensorCoreCandidates, false},
    {"dram__bytes.sum", kDramBytesCandidates, false},
    {"smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", kFfmaCandidates,
     false},
    {"sm__warps_active.avg.pct_of_peak_sustained_active", kOccupancyCandidates,
     false},
    {"smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
     kSyncStallCandidates, false},
    {"smsp__sass_thread_inst_executed_op_fp32_pred_on.sum", kFp32OnlyCandidates,
     false},
};

std::atomic<bool> g_pm_failure_reported{false};

void report_pm_start_failure(const char *stage, CUptiResult result) {
  if (g_pm_failure_reported.exchange(true)) {
    return;
  }
  if (result != CUPTI_SUCCESS) {
    const char *err = nullptr;
    cuptiGetResultString(result, &err);
    std::fprintf(stderr,
                 "Scalene: PM Sampling failed at %s (%s).\n", stage,
                 err != nullptr ? err : "unknown");
  } else {
    std::fprintf(stderr, "Scalene: PM Sampling failed at %s.\n", stage);
  }
}

bool cupti_ok(CUptiResult result) { return result == CUPTI_SUCCESS; }

bool metric_is_sass_counter(const char *name);
bool metric_is_op_counter(const char *name);

bool try_add_metric(CUpti_Profiler_Host_Object *host, const char *metric) {
  CUpti_Profiler_Host_ConfigAddMetrics_Params add = {
      CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  add.pHostObject = host;
  add.ppMetricNames = &metric;
  add.numMetrics = 1;
  return cupti_ok(cuptiProfilerHostConfigAddMetrics(&add));
}

bool init_profiler_host(CUpti_Profiler_Host_Object **out_host) {
  if (out_host == nullptr || g_chip_name.empty()) {
    return false;
  }
  CUpti_Profiler_Host_Initialize_Params host_init = {
      CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  host_init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
  host_init.pChipName = g_chip_name.c_str();
  host_init.pCounterAvailabilityImage =
      g_counter_availability_image.empty()
          ? nullptr
          : g_counter_availability_image.data();
  if (!cupti_ok(cuptiProfilerHostInitialize(&host_init))) {
    return false;
  }
  *out_host = host_init.pHostObject;
  return true;
}

void deinit_profiler_host(CUpti_Profiler_Host_Object *host) {
  if (host == nullptr) {
    return;
  }
  CUpti_Profiler_Host_Deinitialize_Params deinit = {
      CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
  deinit.pHostObject = host;
  cuptiProfilerHostDeinitialize(&deinit);
}

std::vector<std::string> submetric_names_for(CUpti_Profiler_Host_Object *host,
                                              const char *metric_name) {
  std::vector<std::string> out;
  if (host == nullptr || metric_name == nullptr || metric_name[0] == '\0') {
    return out;
  }

  CUpti_Profiler_Host_GetMetricProperties_Params props = {
      CUpti_Profiler_Host_GetMetricProperties_Params_STRUCT_SIZE};
  props.pHostObject = host;
  props.pMetricName = metric_name;
  if (!cupti_ok(cuptiProfilerHostGetMetricProperties(&props))) {
    out.emplace_back(metric_name);
    return out;
  }

  CUpti_Profiler_Host_GetSubMetrics_Params query = {
      CUpti_Profiler_Host_GetSubMetrics_Params_STRUCT_SIZE};
  query.pHostObject = host;
  query.pMetricName = metric_name;
  query.metricType = props.metricType;
  if (!cupti_ok(cuptiProfilerHostGetSubMetrics(&query))) {
    out.emplace_back(metric_name);
    return out;
  }

  std::vector<const char *> names(query.numOfSubmetrics);
  CUpti_Profiler_Host_GetSubMetrics_Params fill = query;
  fill.ppSubMetrics = names.data();
  if (!cupti_ok(cuptiProfilerHostGetSubMetrics(&fill))) {
    out.emplace_back(metric_name);
    return out;
  }
  for (const char *name : names) {
    if (name != nullptr && name[0] != '\0') {
      out.emplace_back(name);
    }
  }
  if (out.empty()) {
    out.emplace_back(metric_name);
  }
  return out;
}

bool submetric_preferred_for_ops(const std::string &name) {
  return name.find(".sum") != std::string::npos ||
         name.find("_pred_on.sum") != std::string::npos;
}

bool metric_slot_is_op_counter(const MetricSlot &slot) {
  return std::strstr(slot.canonical, "inst_executed") != nullptr ||
         std::strstr(slot.canonical, "ffma") != nullptr ||
         std::strstr(slot.canonical, "fp32") != nullptr;
}

std::vector<std::string>
scheduling_candidates(CUpti_Profiler_Host_Object *host,
                      const char *metric_name, bool op_counter) {
  std::vector<std::string> candidates;
  auto append_unique = [&](const std::string &name) {
    for (const std::string &existing : candidates) {
      if (existing == name) {
        return;
      }
    }
    candidates.push_back(name);
  };

  append_unique(metric_name);
  for (const std::string &sub : submetric_names_for(host, metric_name)) {
    if (metric_is_sass_counter(sub.c_str())) {
      continue;
    }
    append_unique(sub);
  }
  if (op_counter) {
    std::stable_sort(
        candidates.begin(), candidates.end(),
        [](const std::string &a, const std::string &b) {
          const bool a_sum = a.find(".sum") != std::string::npos;
          const bool b_sum = b.find(".sum") != std::string::npos;
          if (a_sum != b_sum) {
            return a_sum > b_sum;
          }
          return a.size() > b.size();
        });
  }
  return candidates;
}

bool try_add_metric_candidates(CUpti_Profiler_Host_Object *host,
                               const char *metric_name, bool op_counter,
                               std::string *chosen_raw) {
  for (const std::string &candidate :
       scheduling_candidates(host, metric_name, op_counter)) {
    if (!try_add_metric(host, candidate.c_str())) {
      continue;
    }
    if (chosen_raw != nullptr) {
      *chosen_raw = candidate;
    }
    return true;
  }
  return false;
}

bool add_metric_slot(CUpti_Profiler_Host_Object *host, const MetricSlot &slot) {
  const bool op_slot = metric_slot_is_op_counter(slot);
  bool any = false;
  for (const char *const *candidate = slot.candidates; *candidate != nullptr;
       ++candidate) {
    std::string chosen;
    if (!try_add_metric_candidates(host, *candidate, op_slot, &chosen)) {
      continue;
    }
    g_metric_storage.push_back(chosen);
    g_metric_names.push_back(g_metric_storage.back().c_str());
    g_metric_canonical.emplace_back(slot.canonical);
    any = true;
    if (!slot.all_candidates) {
      return true;
    }
  }
  return any;
}

std::mutex g_samples_mutex;
std::vector<SampleMetrics> g_samples;
std::vector<ArchivedPassBatch> g_archived_pass_batches;
size_t g_processed_sample_count = 0;
// Activity and PM timestamps can use different epochs; calibrate once per session.
int64_t g_timestamp_offset = 0;
bool g_offset_calibrated = false;

std::atomic<int> g_pm_mode{static_cast<int>(PmMode::SAMPLED)};
std::atomic<int> g_preferred_slot{-1};
std::atomic<int> g_force_slot{-1};

// Canonical Python keys for op counters (see scalene_statistics.py).
constexpr const char *kCanonicalDramBytes = "dram__bytes.sum";
constexpr const char *kCanonicalInstExecuted = "sm__inst_executed_realtime.sum";
constexpr const char *kCanonicalFfmaOps =
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum";
constexpr const char *kCanonicalFp32Ops =
    "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum";

struct NamedMetric {
  std::string raw;
  std::string canonical;
};

struct PassStartAttempt {
  size_t slot_index = SIZE_MAX;
  std::vector<NamedMetric> named_metrics;
};

struct MultipassPassDef {
  bool ops_pass = false;
  std::vector<PassStartAttempt> attempts;
};

struct OpSinglePassSet {
  std::string set_name;
  std::vector<NamedMetric> metrics;
  bool has_bytes = false;
  bool has_op = false;
};

std::vector<NamedMetric> g_op_metric_candidates;
std::vector<OpSinglePassSet> g_op_single_pass_sets;
std::vector<OpSinglePassSet> g_discovered_op_sets;
std::vector<NamedMetric> g_discovered_op_metrics;
std::vector<NamedMetric> g_combined_bytes_ops_metrics;
std::vector<MultipassPassDef> g_multipass_passes;
const std::vector<NamedMetric> *g_pending_named_metrics = nullptr;
bool g_pending_named_metrics_require_all = false;
bool g_multipass_plan_ready = false;
bool g_combined_bytes_ops_probed = false;
const char *g_last_pm_fail_stage = nullptr;
CUptiResult g_last_pm_fail_result = CUPTI_SUCCESS;

bool pm_debug_enabled() {
  const char *env = std::getenv("SCALENE_CUPTI_PM_DEBUG");
  return env != nullptr && env[0] != '\0' && env[0] != '0';
}

bool metric_is_dram_bytes(const char *name) {
  return name != nullptr && std::strstr(name, "dram__bytes") != nullptr;
}

bool metric_is_sass_counter(const char *name) {
  return name != nullptr && std::strstr(name, "_sass_") != nullptr;
}

bool metric_is_op_counter(const char *name) {
  if (name == nullptr || std::strstr(name, "inst_executed") == nullptr) {
    return false;
  }
  return std::strstr(name, "ffma") != nullptr ||
         std::strstr(name, "fp32") != nullptr ||
         std::strstr(name, "fp16") != nullptr ||
         std::strstr(name, "hfma") != nullptr ||
         std::strstr(name, "fma") != nullptr ||
         std::strstr(name, "dfma") != nullptr;
}

bool metric_is_pm_sampling_op(const char *name) {
  return metric_is_op_counter(name) && !metric_is_sass_counter(name);
}

bool metric_is_inst_executed_proxy(const char *name) {
  return name != nullptr && std::strstr(name, "inst_executed") != nullptr &&
         !metric_is_sass_counter(name);
}

const char *canonical_for_op_metric(const char *name) {
  if (name == nullptr) {
    return kCanonicalFfmaOps;
  }
  if (std::strstr(name, "fp32") != nullptr) {
    return kCanonicalFp32Ops;
  }
  return kCanonicalFfmaOps;
}

const char *canonical_for_metric(const char *name) {
  if (name == nullptr) {
    return name;
  }
  if (metric_is_dram_bytes(name)) {
    return kCanonicalDramBytes;
  }
  // PM inst_executed counters are instruction counts, not sass FFMA op counts.
  // Avg/rate variants are not comparable to dram__bytes.sum for AI.
  if (metric_is_inst_executed_proxy(name)) {
    if (std::strstr(name, ".avg.") != nullptr ||
        std::strstr(name, "per_cycle") != nullptr) {
      return name;
    }
    return kCanonicalInstExecuted;
  }
  if (metric_is_op_counter(name)) {
    return canonical_for_op_metric(name);
  }
  return name;
}

bool metric_name_schedulable(const char *metric_name) {
  if (metric_name == nullptr || metric_name[0] == '\0') {
    return false;
  }
  CUpti_Profiler_Host_Object *host = nullptr;
  if (!init_profiler_host(&host)) {
    return false;
  }
  const bool ok = try_add_metric(host, metric_name);
  deinit_profiler_host(host);
  return ok;
}

NamedMetric resolve_metric_for_host(CUpti_Profiler_Host_Object *host,
                                    const NamedMetric &metric) {
  (void)host;
  NamedMetric resolved = metric;
  const bool op_counter = metric_is_pm_sampling_op(metric.raw.c_str());
  CUpti_Profiler_Host_Object *lookup = nullptr;
  if (!init_profiler_host(&lookup)) {
    return resolved;
  }
  const std::vector<std::string> candidates =
      scheduling_candidates(lookup, metric.raw.c_str(), op_counter);
  deinit_profiler_host(lookup);
  for (const std::string &candidate : candidates) {
    if (metric_is_sass_counter(candidate.c_str())) {
      continue;
    }
    if (metric_name_schedulable(candidate.c_str())) {
      resolved.raw = candidate;
      resolved.canonical = canonical_for_metric(resolved.raw.c_str());
      break;
    }
  }
  return resolved;
}

void remember_op_metric(const std::string &raw) {
  if (metric_is_sass_counter(raw.c_str())) {
    return;
  }
  for (const NamedMetric &existing : g_op_metric_candidates) {
    if (existing.raw == raw) {
      return;
    }
  }
  g_op_metric_candidates.push_back(
      NamedMetric{raw, canonical_for_metric(raw.c_str())});
}

std::vector<std::string> metrics_in_single_pass_set(const char *set_name) {
  std::vector<std::string> out;
  if (set_name == nullptr || g_chip_name.empty()) {
    return out;
  }

  CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params query = {
      CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params_STRUCT_SIZE};
  query.pChipName = g_chip_name.c_str();
  query.pSinglePassSetName = set_name;
  query.pMetricsBuffer = nullptr;
  query.pMetricsIndicesBuffer = nullptr;
  if (!cupti_ok(cuptiProfilerHostGetMetricsInSinglePassSet(&query))) {
    return out;
  }

  std::vector<size_t> indices(query.numOfMetricsInSinglePassSet);
  std::vector<uint8_t> buffer(query.metricsBufferSize);
  CUpti_Profiler_Host_GetMetricsInSinglePassSet_Params fill = query;
  fill.pMetricsIndicesBuffer = indices.data();
  fill.pMetricsBuffer = buffer.data();
  if (!cupti_ok(cuptiProfilerHostGetMetricsInSinglePassSet(&fill))) {
    return out;
  }

  for (size_t index : indices) {
    if (index >= buffer.size()) {
      continue;
    }
    const char *name = reinterpret_cast<const char *>(&buffer[index]);
    if (name[0] != '\0') {
      out.emplace_back(name);
    }
  }
  return out;
}

void discover_op_metrics_from_host(CUpti_Profiler_Host_Object *host) {
  if (host == nullptr) {
    return;
  }
  for (int type_index = 0; type_index < CUPTI_METRIC_TYPE__COUNT; ++type_index) {
    CUpti_Profiler_Host_GetBaseMetrics_Params query = {
        CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
    query.pHostObject = host;
    query.metricType = static_cast<CUpti_MetricType>(type_index);
    query.ppMetricNames = nullptr;
    if (!cupti_ok(cuptiProfilerHostGetBaseMetrics(&query))) {
      continue;
    }
    std::vector<const char *> names(query.numMetrics);
    CUpti_Profiler_Host_GetBaseMetrics_Params fill = query;
    fill.ppMetricNames = names.data();
    if (!cupti_ok(cuptiProfilerHostGetBaseMetrics(&fill))) {
      continue;
    }
    for (const char *name : names) {
      if (name == nullptr || metric_is_sass_counter(name)) {
        continue;
      }
      if (std::strstr(name, "inst_executed") == nullptr &&
          std::strstr(name, "fma") == nullptr) {
        continue;
      }
      const NamedMetric resolved =
          resolve_metric_for_host(host, NamedMetric{name, canonical_for_metric(name)});
      if (metric_name_schedulable(resolved.raw.c_str())) {
        remember_op_metric(resolved.raw);
      }
    }
  }
}

void discover_schedulable_op_proxies() {
  static const char *const kProxies[] = {
      "sm__inst_executed_realtime.sum",
      "smsp__inst_executed.sum",
      "sm__inst_executed_realtime.avg.per_cycle_active",
      nullptr,
  };
  for (const char *const *proxy = kProxies; *proxy != nullptr; ++proxy) {
    if (metric_name_schedulable(*proxy)) {
      remember_op_metric(*proxy);
    }
  }
}

void filter_schedulable_op_candidates() {
  std::vector<NamedMetric> kept_metrics;
  for (const NamedMetric &metric : g_op_metric_candidates) {
    if (metric_name_schedulable(metric.raw.c_str())) {
      kept_metrics.push_back(metric);
    }
  }
  g_op_metric_candidates = std::move(kept_metrics);

  std::vector<OpSinglePassSet> kept_sets;
  for (const OpSinglePassSet &set_plan : g_op_single_pass_sets) {
    OpSinglePassSet filtered = set_plan;
    filtered.metrics.clear();
    for (const NamedMetric &metric : set_plan.metrics) {
      if (metric_name_schedulable(metric.raw.c_str())) {
        filtered.metrics.push_back(metric);
      }
    }
    if (!filtered.metrics.empty()) {
      kept_sets.push_back(std::move(filtered));
    }
  }
  g_op_single_pass_sets = std::move(kept_sets);

  if (!g_combined_bytes_ops_metrics.empty()) {
    std::vector<NamedMetric> kept_combined;
    for (const NamedMetric &metric : g_combined_bytes_ops_metrics) {
      if (metric_name_schedulable(metric.raw.c_str())) {
        kept_combined.push_back(metric);
      }
    }
    g_combined_bytes_ops_metrics = std::move(kept_combined);
  }
}

void expand_op_single_pass_sets() {
  if (g_chip_name.empty() || g_counter_availability_image.empty()) {
    return;
  }
  CUpti_Profiler_Host_Object *host = nullptr;
  if (!init_profiler_host(&host)) {
    return;
  }
  const std::vector<NamedMetric> original = g_op_metric_candidates;
  for (const NamedMetric &metric : original) {
    const NamedMetric resolved = resolve_metric_for_host(host, metric);
    remember_op_metric(resolved.raw);
  }
  for (OpSinglePassSet &set_plan : g_op_single_pass_sets) {
    for (NamedMetric &metric : set_plan.metrics) {
      metric = resolve_metric_for_host(host, metric);
    }
  }
  if (!g_combined_bytes_ops_metrics.empty()) {
    std::vector<NamedMetric> resolved;
    resolved.reserve(g_combined_bytes_ops_metrics.size());
    for (const NamedMetric &metric : g_combined_bytes_ops_metrics) {
      resolved.push_back(resolve_metric_for_host(host, metric));
    }
    g_combined_bytes_ops_metrics = std::move(resolved);
  }
  discover_op_metrics_from_host(host);
  discover_schedulable_op_proxies();
  filter_schedulable_op_candidates();
  if (pm_debug_enabled()) {
    for (const OpSinglePassSet &set_plan : g_op_single_pass_sets) {
      for (const NamedMetric &metric : set_plan.metrics) {
        std::fprintf(stderr, "Scalene: PM resolved op metric %s\n",
                     metric.raw.c_str());
        for (const std::string &sub :
             submetric_names_for(host, metric.raw.c_str())) {
          std::fprintf(stderr, "Scalene: PM   submetric %s\n", sub.c_str());
        }
      }
    }
  }
  deinit_profiler_host(host);
}

void add_metric_slot_candidates(const MetricSlot &slot) {
  for (const char *const *candidate = slot.candidates; *candidate != nullptr;
       ++candidate) {
    remember_op_metric(*candidate);
  }
}

void discover_pm_single_pass_metrics() {
  g_op_metric_candidates.clear();
  g_op_single_pass_sets.clear();
  g_discovered_op_sets.clear();
  g_discovered_op_metrics.clear();
  g_combined_bytes_ops_metrics.clear();
  g_combined_bytes_ops_probed = false;
  if (g_chip_name.empty()) {
    return;
  }

  CUpti_Profiler_Host_GetSinglePassSets_Params query = {
      CUpti_Profiler_Host_GetSinglePassSets_Params_STRUCT_SIZE};
  query.pChipName = g_chip_name.c_str();
  if (!cupti_ok(cuptiProfilerHostGetSinglePassSets(&query))) {
    return;
  }

  std::vector<const char *> set_names(query.numOfSinglePassSets);
  CUpti_Profiler_Host_GetSinglePassSets_Params fill = query;
  fill.ppSinglePassSets = set_names.data();
  if (!cupti_ok(cuptiProfilerHostGetSinglePassSets(&fill))) {
    return;
  }

  for (const char *set_name : set_names) {
    if (set_name == nullptr) {
      continue;
    }
    const std::vector<std::string> metrics = metrics_in_single_pass_set(set_name);
    if (metrics.empty()) {
      continue;
    }

    OpSinglePassSet set_plan;
    set_plan.set_name = set_name;
    std::vector<NamedMetric> op_metrics_in_set;
    NamedMetric bytes_metric;
    bool has_bytes = false;
    bool has_op = false;
    for (const std::string &metric : metrics) {
      if (metric_is_dram_bytes(metric.c_str())) {
        bytes_metric = NamedMetric{metric, kCanonicalDramBytes};
        has_bytes = true;
      }
      if (metric_is_pm_sampling_op(metric.c_str())) {
        op_metrics_in_set.push_back(
            NamedMetric{metric, canonical_for_metric(metric.c_str())});
        has_op = true;
        remember_op_metric(metric);
      }
    }
    if (has_op && !op_metrics_in_set.empty()) {
      set_plan.metrics = op_metrics_in_set;
      set_plan.has_op = true;
      set_plan.has_bytes = has_bytes;
      g_op_single_pass_sets.push_back(std::move(set_plan));
    }
    if (has_bytes && has_op && g_combined_bytes_ops_metrics.empty()) {
      g_combined_bytes_ops_metrics.push_back(bytes_metric);
      for (const NamedMetric &op : op_metrics_in_set) {
        if (std::strstr(op.raw.c_str(), "pipe_fmaheavy") != nullptr ||
            std::strstr(op.raw.c_str(), "pipe_fmalite") != nullptr) {
          continue;
        }
        if (std::strstr(op.raw.c_str(), "pipe_fma") != nullptr) {
          g_combined_bytes_ops_metrics.push_back(op);
          break;
        }
      }
      if (g_combined_bytes_ops_metrics.size() == 1 &&
          !op_metrics_in_set.empty()) {
        g_combined_bytes_ops_metrics.push_back(op_metrics_in_set.front());
      }
    }
  }

  // Hardcoded fallbacks when discovery misses chip-specific names.
  add_metric_slot_candidates(kMetricSlots[4]);
  add_metric_slot_candidates(kMetricSlots[7]);

  if (pm_debug_enabled()) {
    std::fprintf(stderr, "Scalene: PM discovered %zu op metric candidate(s)",
                 g_op_metric_candidates.size());
    for (const NamedMetric &metric : g_op_metric_candidates) {
      std::fprintf(stderr, ", %s", metric.raw.c_str());
    }
    std::fprintf(stderr, " [%zu op subset(s)]",
                 g_op_single_pass_sets.size());
    for (const OpSinglePassSet &set_plan : g_op_single_pass_sets) {
      std::fprintf(stderr, " {%s:%zu}", set_plan.set_name.c_str(),
                   set_plan.metrics.size());
    }
    if (!g_combined_bytes_ops_metrics.empty()) {
      std::fputs(" [bytes+ops single-pass set candidate]", stderr);
    }
    std::fputc('\n', stderr);
  }
}

void build_multipass_plan() {
  g_multipass_passes.clear();

  MultipassPassDef bw_pass;
  bw_pass.attempts.push_back(PassStartAttempt{0, {}});
  g_multipass_passes.push_back(std::move(bw_pass));

  MultipassPassDef dram_elapsed_pass;
  PassStartAttempt dram_elapsed_only;
  dram_elapsed_only.named_metrics = {
      NamedMetric{"dram__throughput.avg.pct_of_peak_sustained_elapsed",
                  "dram__throughput.avg.pct_of_peak_sustained_elapsed"},
  };
  dram_elapsed_pass.attempts.push_back(std::move(dram_elapsed_only));
  g_multipass_passes.push_back(std::move(dram_elapsed_pass));

  // Run op counters early (pass 2): many GPUs reject sass/pipeline metrics
  // in PM sampling; inst_executed proxies are tried first.
  // after several PM reconfigurations; probing + early scheduling helps AI.
  if (g_combined_bytes_ops_probed && !g_combined_bytes_ops_metrics.empty()) {
    MultipassPassDef combined_pass;
    PassStartAttempt combined;
    combined.named_metrics = g_combined_bytes_ops_metrics;
    combined_pass.attempts.push_back(combined);
    g_multipass_passes.push_back(std::move(combined_pass));
  } else {
    MultipassPassDef ops_pass;
    ops_pass.ops_pass = true;
    PassStartAttempt inst_sum;
    inst_sum.named_metrics = {
        NamedMetric{"sm__inst_executed_realtime.sum", kCanonicalInstExecuted},
        NamedMetric{"smsp__inst_executed.sum", kCanonicalInstExecuted},
    };
    ops_pass.attempts.push_back(std::move(inst_sum));
    if (!g_discovered_op_sets.empty()) {
      for (const OpSinglePassSet &set_plan : g_discovered_op_sets) {
        PassStartAttempt attempt;
        attempt.named_metrics = set_plan.metrics;
        ops_pass.attempts.push_back(std::move(attempt));
      }
    } else {
      for (const NamedMetric &metric : g_discovered_op_metrics) {
        PassStartAttempt attempt;
        attempt.named_metrics = {metric};
        ops_pass.attempts.push_back(attempt);
      }
    }
    g_multipass_passes.push_back(std::move(ops_pass));
  }

  MultipassPassDef sm_pass;
  sm_pass.attempts.push_back(PassStartAttempt{1, {}});
  PassStartAttempt sm_elapsed;
  sm_elapsed.named_metrics = {
      NamedMetric{"sm__throughput.avg.pct_of_peak_sustained_elapsed",
                  "sm__throughput.avg.pct_of_peak_sustained_elapsed"},
  };
  sm_pass.attempts.push_back(std::move(sm_elapsed));
  sm_pass.attempts.push_back(PassStartAttempt{5, {}});
  g_multipass_passes.push_back(std::move(sm_pass));

  // Dedicated rotation pass so tensor-core % is not starved by SM/occ on Ada.
  MultipassPassDef tensor_pass;
  tensor_pass.attempts.push_back(PassStartAttempt{2, {}});
  g_multipass_passes.push_back(std::move(tensor_pass));

  if (!g_combined_bytes_ops_probed) {
    MultipassPassDef bytes_pass;
    PassStartAttempt bytes_named;
    bytes_named.named_metrics = {
        NamedMetric{"dram__bytes.sum", kCanonicalDramBytes},
        NamedMetric{"dram__bytes_read.sum", kCanonicalDramBytes},
    };
    bytes_pass.attempts.push_back(std::move(bytes_named));
    bytes_pass.attempts.push_back(PassStartAttempt{3, {}});
    g_multipass_passes.push_back(std::move(bytes_pass));
  }

  g_multipass_plan_ready = true;
}

size_t multipass_pass_count() {
  return g_multipass_passes.size();
}
// Short enough for typical cupti_bench runs (~1–2 s GPU work); override with
// SCALENE_GPU_PM_MULTIPASS_INTERVAL_MS (milliseconds, 50–60000).
constexpr uint64_t kDefaultMultipassRotateIntervalNs = 300'000'000ULL;

uint64_t multipass_rotate_interval_ns() {
  const char *env = std::getenv("SCALENE_GPU_PM_MULTIPASS_INTERVAL_MS");
  if (env == nullptr || env[0] == '\0') {
    return kDefaultMultipassRotateIntervalNs;
  }
  char *end = nullptr;
  const unsigned long ms = std::strtoul(env, &end, 10);
  if (end == env || ms < 50UL || ms > 60000UL) {
    return kDefaultMultipassRotateIntervalNs;
  }
  return static_cast<uint64_t>(ms) * 1'000'000ULL;
}

size_t g_multipass_pass_index = 0;
bool g_multipass_complete = false;
bool g_multipass_session_active = false;
bool g_multipass_banner_printed = false;
uint64_t g_pass_start_steady_ns = 0;
bool g_profiler_initialized = false;
uint64_t g_pass_activity_min_ns = 0;
uint64_t g_pass_activity_max_ns = 0;

uint64_t steady_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void reset_pass_activity_window() {
  g_pass_activity_min_ns = 0;
  g_pass_activity_max_ns = 0;
}

void archive_current_samples_locked() {
  if (g_samples.empty()) {
    return;
  }
  ArchivedPassBatch batch;
  batch.samples = std::move(g_samples);
  batch.offset_calibrated = g_offset_calibrated;
  batch.timestamp_offset = g_timestamp_offset;
  batch.activity_min_ns = g_pass_activity_min_ns;
  batch.activity_max_ns = g_pass_activity_max_ns;
  g_archived_pass_batches.push_back(std::move(batch));
  g_samples.clear();
  g_processed_sample_count = 0;
  g_offset_calibrated = false;
  g_timestamp_offset = 0;
  reset_pass_activity_window();
}

int64_t calibrate_offset_for_anchor(
    uint64_t anchor_ns, const std::vector<SampleMetrics> &samples) {
  uint64_t nearest = 0;
  uint64_t best_delta = UINT64_MAX;
  for (const SampleMetrics &sample : samples) {
    const uint64_t delta = (anchor_ns > sample.start_ns)
                               ? (anchor_ns - sample.start_ns)
                               : (sample.start_ns - anchor_ns);
    if (delta < best_delta) {
      best_delta = delta;
      nearest = sample.start_ns;
    }
  }
  if (best_delta == UINT64_MAX) {
    return 0;
  }
  return static_cast<int64_t>(anchor_ns) -
         static_cast<int64_t>(nearest);
}

bool ensure_cuda_ready(int device_index) {
  if (cudaSetDevice(device_index) != cudaSuccess) {
    return false;
  }
  // Force primary context creation; required before counter availability.
  cudaFree(0);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess || err == cudaErrorInvalidValue;
}

bool load_counter_availability(int device_index) {
  CUpti_PmSampling_GetCounterAvailability_Params params = {
      CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
  params.deviceIndex = device_index;
  const CUptiResult size_result = cuptiPmSamplingGetCounterAvailability(&params);
  if (!cupti_ok(size_result)) {
    return false;
  }
  g_counter_availability_image.resize(params.counterAvailabilityImageSize);
  params.pCounterAvailabilityImage = g_counter_availability_image.data();
  const CUptiResult fill_result = cuptiPmSamplingGetCounterAvailability(&params);
  if (!cupti_ok(fill_result)) {
    if (fill_result == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) {
      std::fputs(
          "Scalene: GPU PM counters unavailable (insufficient privileges). "
          "Enable GPU performance counters in NVIDIA Control Panel (Developer "
          "settings) or run as administrator.\n",
          stderr);
    }
    return false;
  }
  return true;
}

bool finalize_config_image(CUpti_Profiler_Host_Object *host) {
  CUpti_Profiler_Host_GetConfigImageSize_Params size_params = {
      CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
  size_params.pHostObject = host;
  if (!cupti_ok(cuptiProfilerHostGetConfigImageSize(&size_params))) {
    return false;
  }
  g_config_image.resize(size_params.configImageSize);

  CUpti_Profiler_Host_GetConfigImage_Params image_params = {
      CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
  image_params.pHostObject = host;
  image_params.pConfigImage = g_config_image.data();
  image_params.configImageSize = g_config_image.size();
  return cupti_ok(cuptiProfilerHostGetConfigImage(&image_params));
}

void deinit_host_object(CUpti_Profiler_Host_Object *host) {
  if (host == nullptr) {
    return;
  }
  CUpti_Profiler_Host_Deinitialize_Params deinit = {
      CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
  deinit.pHostObject = host;
  cuptiProfilerHostDeinitialize(&deinit);
}

bool populate_metrics(CUpti_Profiler_Host_Object *host, size_t num_slots) {
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
  for (size_t i = 0; i < num_slots && i < max_slots; ++i) {
    add_metric_slot(host, kMetricSlots[i]);
  }
  return !g_metric_names.empty();
}

bool populate_single_slot(CUpti_Profiler_Host_Object *host, size_t slot_index) {
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
  if (slot_index >= max_slots) {
    return false;
  }
  add_metric_slot(host, kMetricSlots[slot_index]);
  return !g_metric_names.empty();
}

bool config_image_is_pm_single_pass() {
  if (g_config_image.empty()) {
    return false;
  }
  CUpti_Profiler_Host_GetNumOfPasses_Params passes = {
      CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
  passes.pConfigImage = g_config_image.data();
  passes.configImageSize = g_config_image.size();
  if (!cupti_ok(cuptiProfilerHostGetNumOfPasses(&passes))) {
    return false;
  }
  return passes.numOfPasses == 1;
}

bool populate_named_metrics_batch(CUpti_Profiler_Host_Object *host,
                                  const std::vector<NamedMetric> &metrics) {
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  if (metrics.empty()) {
    return false;
  }
  std::vector<const char *> ptrs;
  ptrs.reserve(metrics.size());
  for (const NamedMetric &metric : metrics) {
    g_metric_storage.push_back(metric.raw);
    ptrs.push_back(g_metric_storage.back().c_str());
    g_metric_names.push_back(ptrs.back());
    g_metric_canonical.emplace_back(metric.canonical);
  }
  CUpti_Profiler_Host_ConfigAddMetrics_Params add = {
      CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  add.pHostObject = host;
  add.ppMetricNames = ptrs.data();
  add.numMetrics = ptrs.size();
  if (!cupti_ok(cuptiProfilerHostConfigAddMetrics(&add))) {
    g_metric_names.clear();
    g_metric_storage.clear();
    g_metric_canonical.clear();
    return false;
  }
  return true;
}

bool populate_named_metrics(CUpti_Profiler_Host_Object *host,
                            const std::vector<NamedMetric> &metrics,
                            bool require_all) {
  if (require_all && metrics.size() > 1) {
    return populate_named_metrics_batch(host, metrics);
  }
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  for (const NamedMetric &metric : metrics) {
    std::string chosen;
    const bool op_counter = metric_is_pm_sampling_op(metric.raw.c_str());
    if (!try_add_metric_candidates(host, metric.raw.c_str(), op_counter,
                                   &chosen)) {
      if (require_all) {
        if (pm_debug_enabled()) {
          std::fprintf(stderr,
                       "Scalene: PM ConfigAddMetrics failed for %s.\n",
                       metric.raw.c_str());
        }
        return false;
      }
      continue;
    }
    g_metric_storage.push_back(chosen);
    g_metric_names.push_back(g_metric_storage.back().c_str());
    g_metric_canonical.emplace_back(metric.canonical);
  }
  return !g_metric_names.empty();
}

bool populate_named_metrics(CUpti_Profiler_Host_Object *host,
                            const std::vector<NamedMetric> &metrics) {
  return populate_named_metrics(host, metrics, metrics.size() == 1);
}

bool populate_pending_named(CUpti_Profiler_Host_Object *host, size_t /*arg*/) {
  if (g_pending_named_metrics == nullptr) {
    return false;
  }
  return populate_named_metrics(host, *g_pending_named_metrics,
                                g_pending_named_metrics_require_all);
}

bool try_build_config(CUpti_Profiler_Host_Object *host) {
  if (g_metric_names.empty()) {
    return false;
  }
  return finalize_config_image(host);
}

bool build_config_image_with(bool (*populate)(CUpti_Profiler_Host_Object *, size_t),
                             size_t arg) {
  CUpti_Profiler_Host_Initialize_Params host_init = {
      CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  host_init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
  host_init.pChipName = g_chip_name.c_str();
  host_init.pCounterAvailabilityImage =
      g_counter_availability_image.empty()
          ? nullptr
          : g_counter_availability_image.data();
  if (!cupti_ok(cuptiProfilerHostInitialize(&host_init))) {
    g_last_pm_fail_stage = "profiler_host_init";
    if (pm_debug_enabled()) {
      std::fputs("Scalene: PM build failed at profiler host init.\n", stderr);
    }
    return false;
  }
  CUpti_Profiler_Host_Object *host = host_init.pHostObject;
  if (!populate(host, arg)) {
    g_last_pm_fail_stage = "config_add_metrics";
    if (pm_debug_enabled()) {
      std::fputs("Scalene: PM build failed at ConfigAddMetrics.\n", stderr);
    }
    deinit_host_object(host);
    return false;
  }
  if (!try_build_config(host)) {
    g_last_pm_fail_stage = "get_config_image";
    if (pm_debug_enabled()) {
      std::fputs("Scalene: PM build failed at GetConfigImage.\n", stderr);
    }
    deinit_host_object(host);
    return false;
  }
  deinit_host_object(host);
  return true;
}

bool create_config_image() {
  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
  // Single-metric configs first: multi-metric images can pass GetConfigImage but
  // fail SetConfig with NOT_SUPPORTED on counter-limited GPUs during multipass.
  for (size_t slot_index = 0; slot_index < max_slots; ++slot_index) {
    if (build_config_image_with(populate_single_slot, slot_index)) {
      return true;
    }
  }
  for (size_t num_slots = max_slots; num_slots >= 2; --num_slots) {
    if (build_config_image_with(populate_metrics, num_slots)) {
      return true;
    }
  }
  return false;
}

void reset_pm_for_config_retry() {
  if (g_pm_sampler != nullptr) {
    CUpti_PmSampling_Disable_Params disable = {
        CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    disable.pPmSamplingObject = g_pm_sampler;
    cuptiPmSamplingDisable(&disable);
    g_pm_sampler = nullptr;
  }
  if (g_host_object != nullptr) {
    CUpti_Profiler_Host_Deinitialize_Params deinit = {
        CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    deinit.pHostObject = g_host_object;
    cuptiProfilerHostDeinitialize(&deinit);
    g_host_object = nullptr;
  }
  g_config_image.clear();
  g_counter_data_image.clear();
}

bool try_set_pm_config(int device_index) {
  struct ConfigTry {
    CUpti_PmSampling_TriggerMode trigger;
    uint64_t interval;
    CUpti_PmSampling_HardwareBuffer_AppendMode append;
  };
  const ConfigTry tries[] = {
      {CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL,
       kSamplingIntervalGpuTimeNs,
       CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST},
      {CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL,
       kSamplingIntervalGpuTimeNs,
       CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST},
      {CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL,
       kSamplingIntervalSysclkCycles,
       CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST},
      {CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_SYSCLK_INTERVAL,
       kSamplingIntervalSysclkCycles,
       CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST},
  };

  for (const ConfigTry &attempt : tries) {
    if (attempt.trigger == CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL &&
        !supports_gpu_time_trigger(device_index)) {
      continue;
    }
    CUpti_PmSampling_SetConfig_Params config = {
        CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
    config.pPmSamplingObject = g_pm_sampler;
    config.pConfig = g_config_image.data();
    config.configSize = g_config_image.size();
    config.hardwareBufferSize = kHardwareBufferSize;
    config.triggerMode = attempt.trigger;
    config.samplingInterval = attempt.interval;
    config.hwBufferAppendMode = attempt.append;
    if (cupti_ok(cuptiPmSamplingSetConfig(&config))) {
      return true;
    }
  }
  return false;
}

bool init_host_object();
bool init_counter_data_image();
void shutdown_locked(bool deinit_profiler);

void log_pm_start_failure(const char *stage, CUptiResult result) {
  g_last_pm_fail_stage = stage;
  g_last_pm_fail_result = result;
  if (!pm_debug_enabled()) {
    return;
  }
  if (result != CUPTI_SUCCESS) {
    const char *err = nullptr;
    cuptiGetResultString(result, &err);
    std::fprintf(stderr, "Scalene: PM start failed at %s (%s).\n", stage,
                 err != nullptr ? err : "unknown");
  } else {
    std::fprintf(stderr, "Scalene: PM start failed at %s.\n", stage);
  }
}

bool try_start_with_config(int device_index,
                           bool (*populate)(CUpti_Profiler_Host_Object *, size_t),
                           size_t arg) {
  g_last_pm_fail_stage = nullptr;
  g_last_pm_fail_result = CUPTI_SUCCESS;
  if (!build_config_image_with(populate, arg)) {
    log_pm_start_failure(g_last_pm_fail_stage != nullptr ? g_last_pm_fail_stage
                                                         : "build_config_image",
                         CUPTI_ERROR_NOT_SUPPORTED);
    return false;
  }
  if (!init_host_object()) {
    log_pm_start_failure("init_host_object", CUPTI_ERROR_UNKNOWN);
    reset_pm_for_config_retry();
    return false;
  }

  CUpti_PmSampling_Enable_Params enable = {
      CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
  enable.deviceIndex = device_index;
  const CUptiResult enable_result = cuptiPmSamplingEnable(&enable);
  if (!cupti_ok(enable_result)) {
    log_pm_start_failure("cuptiPmSamplingEnable", enable_result);
    reset_pm_for_config_retry();
    return false;
  }
  g_pm_sampler = enable.pPmSamplingObject;

  if (!try_set_pm_config(device_index)) {
    log_pm_start_failure("cuptiPmSamplingSetConfig", CUPTI_ERROR_NOT_SUPPORTED);
    reset_pm_for_config_retry();
    return false;
  }
  if (!init_counter_data_image()) {
    log_pm_start_failure("init_counter_data_image", CUPTI_ERROR_UNKNOWN);
    reset_pm_for_config_retry();
    return false;
  }

  CUpti_PmSampling_Start_Params start_params = {
      CUpti_PmSampling_Start_Params_STRUCT_SIZE};
  start_params.pPmSamplingObject = g_pm_sampler;
  const CUptiResult start_result = cuptiPmSamplingStart(&start_params);
  if (!cupti_ok(start_result)) {
    log_pm_start_failure("cuptiPmSamplingStart", start_result);
    reset_pm_for_config_retry();
    return false;
  }
  return true;
}

bool probe_named_metrics(int device_index,
                         const std::vector<NamedMetric> &metrics,
                         bool require_all) {
  if (metrics.empty() || g_active.load()) {
    return false;
  }
  g_pending_named_metrics = &metrics;
  g_pending_named_metrics_require_all = require_all;
  const bool started =
      try_start_with_config(device_index, populate_pending_named, 0);
  g_pending_named_metrics = nullptr;
  g_pending_named_metrics_require_all = false;
  shutdown_locked(false);
  return started;
}

bool probe_single_slot(int device_index, size_t slot_index) {
  if (g_active.load()) {
    return false;
  }
  const bool started =
      try_start_with_config(device_index, populate_single_slot, slot_index);
  shutdown_locked(false);
  return started;
}

void append_unique_op_metric(std::vector<NamedMetric> *out,
                             const NamedMetric &metric) {
  for (const NamedMetric &existing : *out) {
    if (existing.raw == metric.raw) {
      return;
    }
  }
  out->push_back(metric);
}

void probe_pm_sampling_op_metrics(int device_index) {
  g_discovered_op_metrics.clear();
  g_discovered_op_sets.clear();
  g_combined_bytes_ops_probed = false;
  if (!g_profiler_initialized || g_chip_name.empty() ||
      g_counter_availability_image.empty()) {
    return;
  }
  if (!ensure_cuda_ready(device_index)) {
    return;
  }

  if (!g_combined_bytes_ops_metrics.empty() &&
      probe_named_metrics(device_index, g_combined_bytes_ops_metrics, true)) {
    g_combined_bytes_ops_probed = true;
    if (pm_debug_enabled()) {
      std::fprintf(stderr,
                   "Scalene: PM probe OK for combined bytes+ops (%zu metrics).\n",
                   g_combined_bytes_ops_metrics.size());
    }
    return;
  }
  g_combined_bytes_ops_metrics.clear();

  for (const OpSinglePassSet &set_plan : g_op_single_pass_sets) {
    OpSinglePassSet working = set_plan;
    bool set_works = false;

    for (const NamedMetric &metric : set_plan.metrics) {
      if (!probe_named_metrics(device_index, {metric}, false)) {
        if (pm_debug_enabled()) {
          std::fprintf(stderr,
                       "Scalene: PM probe failed for %s at %s.\n",
                       metric.raw.c_str(),
                       g_last_pm_fail_stage != nullptr ? g_last_pm_fail_stage
                                                       : "unknown");
        }
        continue;
      }
      working.metrics = {metric};
      set_works = true;
      if (pm_debug_enabled()) {
        std::fprintf(stderr, "Scalene: PM probe OK for %s.\n",
                     metric.raw.c_str());
      }
      break;
    }

    if (!set_works && set_plan.metrics.size() > 1 &&
        probe_named_metrics(device_index, set_plan.metrics, true)) {
      working = set_plan;
      set_works = true;
      if (pm_debug_enabled()) {
        std::fprintf(stderr,
                     "Scalene: PM probe OK for op group %s (%zu metrics).\n",
                     set_plan.set_name.c_str(), set_plan.metrics.size());
      }
    }

    if (!set_works) {
      if (pm_debug_enabled()) {
        std::fprintf(stderr,
                     "Scalene: PM probe failed for op group %s (%zu metrics).\n",
                     set_plan.set_name.c_str(), set_plan.metrics.size());
      }
      continue;
    }

    g_discovered_op_sets.push_back(working);
    for (const NamedMetric &metric : working.metrics) {
      append_unique_op_metric(&g_discovered_op_metrics, metric);
    }
    break;
  }

  if (g_discovered_op_sets.empty()) {
    std::vector<NamedMetric> passed;
    for (const NamedMetric &metric : g_op_metric_candidates) {
      if (!probe_named_metrics(device_index, {metric}, false)) {
        continue;
      }
      append_unique_op_metric(&passed, metric);
      if (pm_debug_enabled()) {
        std::fprintf(stderr, "Scalene: PM probe OK for %s.\n",
                     metric.raw.c_str());
      }
    }

    const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
    for (size_t slot_index : {static_cast<size_t>(4), static_cast<size_t>(7)}) {
      if (slot_index >= max_slots) {
        continue;
      }
      if (!passed.empty()) {
        break;
      }
      if (!probe_single_slot(device_index, slot_index)) {
        continue;
      }
      NamedMetric slot_metric{kMetricSlots[slot_index].canonical,
                              kMetricSlots[slot_index].canonical};
      for (const char *const *candidate = kMetricSlots[slot_index].candidates;
           *candidate != nullptr; ++candidate) {
        slot_metric.raw = *candidate;
        break;
      }
      append_unique_op_metric(&passed, slot_metric);
      if (pm_debug_enabled()) {
        std::fprintf(stderr, "Scalene: PM probe OK for slot %zu (%s).\n",
                     slot_index, slot_metric.raw.c_str());
      }
    }
    g_discovered_op_metrics = std::move(passed);
  }

  if (g_discovered_op_metrics.empty() && !g_combined_bytes_ops_probed) {
    std::fputs(
        "Scalene: PM op counters are not startable in PM sampling on this "
        "GPU; using roofline AI estimate from FLOP% and bytes.\n",
        stderr);
  } else if (pm_debug_enabled()) {
    std::fprintf(stderr,
                 "Scalene: PM probe selected %zu op metric(s) for multi-pass.\n",
                 g_discovered_op_metrics.size());
  }
}

void refresh_multipass_plan(int device_index) {
  discover_pm_single_pass_metrics();
  expand_op_single_pass_sets();
  probe_pm_sampling_op_metrics(device_index);
  build_multipass_plan();
}

bool init_host_object() {
  CUpti_Profiler_Host_Initialize_Params host_init = {
      CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  host_init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
  host_init.pChipName = g_chip_name.c_str();
  host_init.pCounterAvailabilityImage =
      g_counter_availability_image.empty()
          ? nullptr
          : g_counter_availability_image.data();
  if (!cupti_ok(cuptiProfilerHostInitialize(&host_init))) {
    return false;
  }
  g_host_object = host_init.pHostObject;
  // Host used at evaluation time must include the same metrics as the config.
  for (const char *name : g_metric_names) {
    try_add_metric(g_host_object, name);
  }
  return true;
}

bool init_counter_data_image() {
  CUpti_PmSampling_GetCounterDataSize_Params size_params = {
      CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
  size_params.pPmSamplingObject = g_pm_sampler;
  size_params.pMetricNames = g_metric_names.data();
  size_params.numMetrics = g_metric_names.size();
  size_params.maxSamples = kMaxPmSamples;
  if (!cupti_ok(cuptiPmSamplingGetCounterDataSize(&size_params))) {
    return false;
  }
  g_counter_data_image.resize(size_params.counterDataSize);

  CUpti_PmSampling_CounterDataImage_Initialize_Params init_params = {
      CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  init_params.pPmSamplingObject = g_pm_sampler;
  init_params.counterDataSize = g_counter_data_image.size();
  init_params.pCounterData = g_counter_data_image.data();
  return cupti_ok(cuptiPmSamplingCounterDataImageInitialize(&init_params));
}

void reset_counter_data_image() {
  if (g_pm_sampler == nullptr || g_counter_data_image.empty()) {
    return;
  }
  CUpti_PmSampling_CounterDataImage_Initialize_Params init_params = {
      CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  init_params.pPmSamplingObject = g_pm_sampler;
  init_params.counterDataSize = g_counter_data_image.size();
  init_params.pCounterData = g_counter_data_image.data();
  if (cupti_ok(cuptiPmSamplingCounterDataImageInitialize(&init_params))) {
    g_processed_sample_count = 0;
  }
}

void evaluate_decoded_samples() {
  if (g_host_object == nullptr || g_pm_sampler == nullptr ||
      g_counter_data_image.empty() || g_metric_names.empty()) {
    return;
  }

  CUpti_PmSampling_GetCounterDataInfo_Params info = {
      CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
  info.pCounterDataImage = g_counter_data_image.data();
  info.counterDataImageSize = g_counter_data_image.size();
  if (!cupti_ok(cuptiPmSamplingGetCounterDataInfo(&info))) {
    return;
  }

  std::vector<SampleMetrics> fresh;
  fresh.reserve(info.numCompletedSamples - g_processed_sample_count);

  std::vector<double> metric_values(g_metric_names.size());
  for (size_t sample_index = g_processed_sample_count;
       sample_index < info.numCompletedSamples; ++sample_index) {
    CUpti_PmSampling_CounterData_GetSampleInfo_Params sample_info = {
        CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
    sample_info.pPmSamplingObject = g_pm_sampler;
    sample_info.pCounterDataImage = g_counter_data_image.data();
    sample_info.counterDataImageSize = g_counter_data_image.size();
    sample_info.sampleIndex = sample_index;
    if (!cupti_ok(cuptiPmSamplingCounterDataGetSampleInfo(&sample_info))) {
      continue;
    }

    CUpti_Profiler_Host_EvaluateToGpuValues_Params eval_params = {
        CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    eval_params.pHostObject = g_host_object;
    eval_params.pCounterDataImage = g_counter_data_image.data();
    eval_params.counterDataImageSize = g_counter_data_image.size();
    eval_params.ppMetricNames = g_metric_names.data();
    eval_params.numMetrics = g_metric_names.size();
    eval_params.rangeIndex = sample_index;
    eval_params.pMetricValues = metric_values.data();
    if (!cupti_ok(cuptiProfilerHostEvaluateToGpuValues(&eval_params))) {
      continue;
    }

    SampleMetrics sample;
    sample.start_ns = sample_info.startTimestamp;
    sample.end_ns = sample_info.endTimestamp;
    for (size_t i = 0; i < g_metric_names.size(); ++i) {
      sample.values[g_metric_canonical[i]] += metric_values[i];
    }
    fresh.push_back(std::move(sample));
  }

  if (!fresh.empty()) {
    std::lock_guard<std::mutex> lock(g_samples_mutex);
    g_samples.insert(g_samples.end(), fresh.begin(), fresh.end());
  }
  g_processed_sample_count = info.numCompletedSamples;
}

void shutdown_locked(bool deinit_profiler = true) {
  if (g_pm_sampler != nullptr) {
    CUpti_PmSampling_Stop_Params stop_params = {
        CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
    stop_params.pPmSamplingObject = g_pm_sampler;
    cuptiPmSamplingStop(&stop_params);

    CUpti_PmSampling_Disable_Params disable = {
        CUpti_PmSampling_Disable_Params_STRUCT_SIZE};
    disable.pPmSamplingObject = g_pm_sampler;
    cuptiPmSamplingDisable(&disable);
    g_pm_sampler = nullptr;
  }

  if (g_host_object != nullptr) {
    CUpti_Profiler_Host_Deinitialize_Params deinit = {
        CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    deinit.pHostObject = g_host_object;
    cuptiProfilerHostDeinitialize(&deinit);
    g_host_object = nullptr;
  }

  g_config_image.clear();
  g_counter_data_image.clear();
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  g_active.store(false);
  g_timestamp_offset = 0;
  g_offset_calibrated = false;

  if (deinit_profiler && g_profiler_initialized) {
    CUpti_Profiler_DeInitialize_Params profiler_deinit = {
        CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
    cuptiProfilerDeInitialize(&profiler_deinit);
    g_profiler_initialized = false;
    g_chip_name.clear();
    g_counter_availability_image.clear();
  }
}

}  // namespace

void note_activity_timestamp(uint64_t activity_ns) {
  if (activity_ns == 0) {
    return;
  }
  if (g_pass_activity_min_ns == 0 || activity_ns < g_pass_activity_min_ns) {
    g_pass_activity_min_ns = activity_ns;
  }
  if (activity_ns > g_pass_activity_max_ns) {
    g_pass_activity_max_ns = activity_ns;
  }
}

bool start(int device_index) {
  if (static_cast<PmMode>(g_pm_mode.load()) == PmMode::RANGE) {
    return false;
  }
  if (g_active.load()) {
    return true;
  }
  if (g_pm_start_failed.load()) {
    return false;
  }
  if (!ensure_cuda_ready(device_index)) {
    return false;
  }

  const bool initial_profiler_session = !g_profiler_initialized;
  if (initial_profiler_session) {
    CUpti_Profiler_Initialize_Params profiler_init = {
        CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    const CUptiResult profiler_init_result =
        cuptiProfilerInitialize(&profiler_init);
    if (!cupti_ok(profiler_init_result)) {
      report_pm_start_failure("cuptiProfilerInitialize", profiler_init_result);
      g_pm_start_failed.store(true);
      return false;
    }
    g_profiler_initialized = true;

    CUpti_Device_GetChipName_Params chip = {
        CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    chip.deviceIndex = device_index;
    if (!cupti_ok(cuptiDeviceGetChipName(&chip))) {
      shutdown_locked(true);
      g_pm_start_failed.store(true);
      return false;
    }
    g_chip_name = chip.pChipName;

    if (!load_counter_availability(device_index)) {
      shutdown_locked(true);
      g_pm_start_failed.store(true);
      return false;
    }
    refresh_multipass_plan(device_index);
  } else if (g_chip_name.empty() || g_counter_availability_image.empty()) {
    CUpti_Device_GetChipName_Params chip = {
        CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    chip.deviceIndex = device_index;
    if (!cupti_ok(cuptiDeviceGetChipName(&chip))) {
      return false;
    }
    g_chip_name = chip.pChipName;
    if (!load_counter_availability(device_index)) {
      return false;
    }
    if (!g_multipass_plan_ready) {
      refresh_multipass_plan(device_index);
    }
  }

  if (!g_multipass_plan_ready) {
    refresh_multipass_plan(device_index);
  }

  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);

  bool started = false;
  const PmMode mode = static_cast<PmMode>(g_pm_mode.load());
  const int forced = g_force_slot.exchange(-1);
  if (g_pending_named_metrics != nullptr &&
      !g_pending_named_metrics->empty()) {
    started =
        try_start_with_config(device_index, populate_pending_named, 0);
  } else if (forced >= 0 && static_cast<size_t>(forced) < max_slots) {
    started = try_start_with_config(device_index, populate_single_slot,
                                    static_cast<size_t>(forced));
  } else if (mode == PmMode::MULTIPASS) {
    if (g_multipass_session_active) {
      return false;
    }
    g_multipass_pass_index = 0;
    g_multipass_complete = false;
    if (!g_multipass_passes.empty()) {
      const MultipassPassDef &pass = g_multipass_passes[0];
      for (const PassStartAttempt &attempt : pass.attempts) {
        if (!attempt.named_metrics.empty()) {
          g_pending_named_metrics = &attempt.named_metrics;
          g_pending_named_metrics_require_all =
              attempt.named_metrics.size() > 1;
          started =
              try_start_with_config(device_index, populate_pending_named, 0);
          g_pending_named_metrics = nullptr;
          g_pending_named_metrics_require_all = false;
        } else if (attempt.slot_index < max_slots) {
          started = try_start_with_config(device_index, populate_single_slot,
                                          attempt.slot_index);
        }
        if (started) {
          break;
        }
      }
    }
  } else {
    const int preferred = g_preferred_slot.load();
    if (preferred >= 0 && static_cast<size_t>(preferred) < max_slots) {
      started = try_start_with_config(device_index, populate_single_slot,
                                      static_cast<size_t>(preferred));
    } else {
      for (size_t slot_index = 0; slot_index < max_slots; ++slot_index) {
        if (try_start_with_config(device_index, populate_single_slot,
                                  slot_index)) {
          started = true;
          break;
        }
      }
      if (!started) {
        for (size_t num_slots = max_slots; num_slots >= 2; --num_slots) {
          if (try_start_with_config(device_index, populate_metrics, num_slots)) {
            started = true;
            break;
          }
        }
      }
    }
  }
  if (!started) {
    if (initial_profiler_session) {
      report_pm_start_failure("cuptiPmSamplingSetConfig",
                              CUPTI_ERROR_NOT_SUPPORTED);
      shutdown_locked(true);
      g_pm_start_failed.store(true);
    } else {
      shutdown_locked(false);
    }
    return false;
  }

  g_pm_failure_reported.store(false);

  if (mode == PmMode::MULTIPASS) {
    if (pm_debug_enabled()) {
      std::fprintf(stderr,
                   "Scalene: PM multi-pass active (pass %zu/%zu, metric",
                   g_multipass_pass_index + 1, multipass_pass_count());
      for (size_t i = 0; i < g_metric_canonical.size(); ++i) {
        const char *raw =
            i < g_metric_storage.size() ? g_metric_storage[i].c_str() : nullptr;
        const char *canonical = g_metric_canonical[i].c_str();
        if (raw != nullptr && std::strcmp(raw, canonical) != 0) {
          std::fprintf(stderr, ", %s (raw %s)", canonical, raw);
        } else {
          std::fprintf(stderr, ", %s", canonical);
        }
      }
      std::fputs(").\n", stderr);
    } else if (!g_multipass_banner_printed) {
      std::fprintf(stderr,
                   "Scalene: PM multi-pass active (%zu passes).\n",
                   multipass_pass_count());
      g_multipass_banner_printed = true;
    }
  } else if (pm_debug_enabled()) {
    std::fprintf(stderr, "Scalene: PM Sampling active (%zu metric",
                 g_metric_canonical.size());
    for (size_t i = 0; i < g_metric_canonical.size(); ++i) {
      const char *raw =
          i < g_metric_storage.size() ? g_metric_storage[i].c_str() : nullptr;
      const char *canonical = g_metric_canonical[i].c_str();
      if (raw != nullptr && std::strcmp(raw, canonical) != 0) {
        std::fprintf(stderr, ", %s (raw %s)", canonical, raw);
      } else {
        std::fprintf(stderr, ", %s", canonical);
      }
    }
    std::fputs(").\n", stderr);
  }

  g_pass_start_steady_ns = steady_now_ns();

  g_active.store(true);
  if (mode == PmMode::MULTIPASS && !g_multipass_session_active) {
    g_multipass_session_active = true;
  }
  reset_pass_activity_window();
  g_timestamp_offset = 0;
  g_offset_calibrated = false;
  return true;
}

void stop() {
  if (g_active.load()) {
    if (g_pm_sampler != nullptr) {
      CUpti_PmSampling_Stop_Params stop_params = {
          CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
      stop_params.pPmSamplingObject = g_pm_sampler;
      cuptiPmSamplingStop(&stop_params);
    }
    flush();
  }
  shutdown_locked(true);
  std::lock_guard<std::mutex> lock(g_samples_mutex);
  g_samples.clear();
  g_archived_pass_batches.clear();
  g_processed_sample_count = 0;
  g_multipass_pass_index = 0;
  g_multipass_complete = false;
  g_multipass_session_active = false;
  g_multipass_banner_printed = false;
  reset_pass_activity_window();
}

void flush() {
  if (!g_active.load() || g_pm_sampler == nullptr ||
      g_counter_data_image.empty()) {
    return;
  }

  // Drain the hardware buffer in batches (see CUPTI pm_sampling sample).
  for (;;) {
    CUpti_PmSampling_DecodeData_Params decode = {
        CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
    decode.pPmSamplingObject = g_pm_sampler;
    decode.pCounterDataImage = g_counter_data_image.data();
    decode.counterDataImageSize = g_counter_data_image.size();
    if (!cupti_ok(cuptiPmSamplingDecodeData(&decode))) {
      break;
    }
    evaluate_decoded_samples();
    if (decode.decodeStopReason ==
        CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS) {
      break;
    }
    reset_counter_data_image();
  }
}

bool metric_is_rate(const char *name) {
  return std::strstr(name, ".pct") != nullptr ||
         std::strstr(name, ".ratio") != nullptr ||
         std::strstr(name, ".avg.") != nullptr;
}

void reset_timestamp_calibration() {
  g_timestamp_offset = 0;
  g_offset_calibrated = false;
}

void calibrate_timestamp_offset(uint64_t kernel_start_ns) {
  if (g_offset_calibrated) {
    return;
  }
  uint64_t nearest = 0;
  uint64_t best_delta = UINT64_MAX;
  auto consider = [&](const SampleMetrics &sample) {
    const uint64_t delta = (kernel_start_ns > sample.start_ns)
                               ? (kernel_start_ns - sample.start_ns)
                               : (sample.start_ns - kernel_start_ns);
    if (delta < best_delta) {
      best_delta = delta;
      nearest = sample.start_ns;
    }
  };
  for (const ArchivedPassBatch &batch : g_archived_pass_batches) {
    for (const SampleMetrics &sample : batch.samples) {
      consider(sample);
    }
  }
  for (const SampleMetrics &sample : g_samples) {
    consider(sample);
  }
  if (best_delta == UINT64_MAX) {
    return;
  }
  g_timestamp_offset =
      static_cast<int64_t>(kernel_start_ns) - static_cast<int64_t>(nearest);
  g_offset_calibrated = true;
}

void prepare_calibration_anchor(uint64_t kernel_start_ns) {
  reset_timestamp_calibration();
  calibrate_timestamp_offset(kernel_start_ns);
}

void counters_for_window(uint64_t start_ns, uint64_t end_ns,
                         std::unordered_map<std::string, double> &out) {
  if (start_ns >= end_ns) {
    return;
  }

  std::lock_guard<std::mutex> lock(g_samples_mutex);
  const bool have_archived = !g_archived_pass_batches.empty();
  if (g_samples.empty() && !have_archived) {
    return;
  }

  std::unordered_map<std::string, double> rate_weight;

  auto accumulate_batch = [&](const std::vector<SampleMetrics> &samples,
                              int64_t offset, bool offset_valid,
                              uint64_t activity_min_ns,
                              uint64_t activity_max_ns) {
    if (samples.empty()) {
      return;
    }
    uint64_t window_start = start_ns;
    uint64_t window_end = end_ns;
    if (activity_min_ns > 0 && activity_max_ns > activity_min_ns) {
      window_start = std::max(window_start, activity_min_ns);
      window_end = std::min(window_end, activity_max_ns);
      if (window_end <= window_start) {
        return;
      }
    }
    if (!offset_valid) {
      offset = calibrate_offset_for_anchor(window_start, samples);
    }
    const int64_t adj_start =
        static_cast<int64_t>(window_start) - offset;
    const int64_t adj_end = static_cast<int64_t>(window_end) - offset;
    if (adj_end <= adj_start) {
      return;
    }
    for (const SampleMetrics &sample : samples) {
      if (sample.end_ns <= sample.start_ns) {
        continue;
      }
      const int64_t sample_start = static_cast<int64_t>(sample.start_ns);
      const int64_t sample_end = static_cast<int64_t>(sample.end_ns);
      const int64_t overlap_start = std::max(adj_start, sample_start);
      const int64_t overlap_end = std::min(adj_end, sample_end);
      if (overlap_end <= overlap_start) {
        continue;
      }
      const double sample_duration =
          static_cast<double>(sample.end_ns - sample.start_ns);
      const double overlap_fraction =
          static_cast<double>(overlap_end - overlap_start) / sample_duration;
      for (const auto &entry : sample.values) {
        if (metric_is_rate(entry.first.c_str())) {
          out[entry.first] += entry.second * overlap_fraction;
          rate_weight[entry.first] += overlap_fraction;
        } else {
          out[entry.first] += entry.second * overlap_fraction;
        }
      }
    }
  };

  for (const ArchivedPassBatch &batch : g_archived_pass_batches) {
    accumulate_batch(batch.samples, batch.timestamp_offset,
                     batch.offset_calibrated, batch.activity_min_ns,
                     batch.activity_max_ns);
  }
  int64_t live_offset = g_timestamp_offset;
  bool live_valid = g_offset_calibrated;
  if (!live_valid && !g_samples.empty()) {
    live_offset = calibrate_offset_for_anchor(start_ns, g_samples);
    live_valid = true;
  }
  accumulate_batch(g_samples, live_offset, live_valid, g_pass_activity_min_ns,
                   g_pass_activity_max_ns);

  for (auto &entry : out) {
    const auto weight_it = rate_weight.find(entry.first);
    if (weight_it != rate_weight.end() && weight_it->second > 0.0) {
      entry.second /= weight_it->second;
    }
  }
}

bool is_active() { return g_active.load(); }

bool has_pm_samples() {
  std::lock_guard<std::mutex> lock(g_samples_mutex);
  if (!g_samples.empty()) {
    return true;
  }
  for (const ArchivedPassBatch &batch : g_archived_pass_batches) {
    if (!batch.samples.empty()) {
      return true;
    }
  }
  return false;
}

bool start_failed() { return g_pm_start_failed.load(); }

void set_pm_mode(PmMode mode) { g_pm_mode.store(static_cast<int>(mode)); }

PmMode pm_mode() { return static_cast<PmMode>(g_pm_mode.load()); }

void set_preferred_slot(int slot_index) { g_preferred_slot.store(slot_index); }

int preferred_slot() { return g_preferred_slot.load(); }

bool multipass_session_active() { return g_multipass_session_active; }

void maybe_rotate_multipass(int device_index) {
  if (static_cast<PmMode>(g_pm_mode.load()) != PmMode::MULTIPASS ||
      g_multipass_complete || !g_active.load()) {
    return;
  }
  const uint64_t now = steady_now_ns();
  if (now - g_pass_start_steady_ns < multipass_rotate_interval_ns()) {
    return;
  }
  flush();
  {
    std::lock_guard<std::mutex> lock(g_samples_mutex);
    archive_current_samples_locked();
  }
  shutdown_locked(false);
  g_multipass_pass_index++;
  while (g_multipass_pass_index < g_multipass_passes.size()) {
    const MultipassPassDef &pass = g_multipass_passes[g_multipass_pass_index];
    const size_t max_slots =
        sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);

    auto try_pass_attempts = [&](bool recycled_profiler) -> bool {
      if (recycled_profiler) {
        shutdown_locked(true);
        if (!load_counter_availability(device_index)) {
          return false;
        }
      }
      for (const PassStartAttempt &attempt : pass.attempts) {
        bool attempt_started = false;
        if (!attempt.named_metrics.empty()) {
          g_pending_named_metrics = &attempt.named_metrics;
          g_pending_named_metrics_require_all =
              attempt.named_metrics.size() > 1;
          attempt_started = start(device_index);
          g_pending_named_metrics = nullptr;
          g_pending_named_metrics_require_all = false;
        } else if (attempt.slot_index < max_slots) {
          g_force_slot.store(static_cast<int>(attempt.slot_index));
          attempt_started = start(device_index);
        }
        if (attempt_started) {
          return true;
        }
        if (pm_debug_enabled()) {
          std::fprintf(stderr,
                       "Scalene: PM multi-pass pass %zu attempt failed",
                       g_multipass_pass_index + 1);
          if (!attempt.named_metrics.empty()) {
            for (const NamedMetric &metric : attempt.named_metrics) {
              std::fprintf(stderr, " (metric %s)", metric.raw.c_str());
            }
          } else {
            std::fprintf(stderr, " (slot %zu)", attempt.slot_index);
          }
          if (g_last_pm_fail_stage != nullptr) {
            std::fprintf(stderr, " at %s", g_last_pm_fail_stage);
          }
          std::fputc('\n', stderr);
        }
      }
      return false;
    };

    bool pass_started = try_pass_attempts(false);
    if (!pass_started && pass.ops_pass) {
      if (pm_debug_enabled()) {
        std::fputs(
            "Scalene: PM retrying ops pass after full profiler recycle.\n",
            stderr);
      }
      pass_started = try_pass_attempts(true);
    }
    if (pass_started) {
      g_pass_start_steady_ns = steady_now_ns();
      return;
    }
    if (pm_debug_enabled()) {
      std::fprintf(
          stderr,
          "Scalene: PM multi-pass pass %zu/%zu failed to start; trying next.\n",
          g_multipass_pass_index + 1, multipass_pass_count());
    }
    g_multipass_pass_index++;
  }
  g_multipass_complete = true;
}

void finalize_multipass() {
  if (static_cast<PmMode>(g_pm_mode.load()) != PmMode::MULTIPASS) {
    return;
  }
  flush();
  std::lock_guard<std::mutex> lock(g_samples_mutex);
  archive_current_samples_locked();
  if (g_multipass_pass_index + 1 < g_multipass_passes.size() &&
      !g_multipass_complete) {
    std::fprintf(
        stderr,
        "Scalene: PM multi-pass incomplete (%zu/%zu passes). "
        "FLOP%% and AI need all passes during GPU work.\n",
        g_multipass_pass_index + 1, multipass_pass_count());
  }
  g_multipass_complete = true;
}

}  // namespace scalene_cupti_pm
