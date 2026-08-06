// CUPTI Range Profiler: exact per-kernel hardware counters on selected lines.
//
// Uses the CUDA 13 cuptiRangeProfiler API (AutoRange). Hardware limits one
// counter group per launch window, so metric passes rotate across sync points
// (one pass per targeted launch/sync cycle). Mutually exclusive with PM Sampling.

#include "scalene_cupti_range.hpp"

#include <cupti.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_range_profiler.h>
#include <cupti_target.h>

#include <nvperf_target.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace scalene_cupti_range {
namespace {

constexpr size_t kMaxProfiledKernelsPerSync = 64;
constexpr size_t kMaxRangeTargets = 32;

struct TargetLine {
  std::string filename;
  int lineno = 0;
};

struct CounterRecord {
  std::string filename;
  int lineno = 0;
  std::unordered_map<std::string, double> counters;
};

struct LineKeyHash {
  size_t operator()(const std::pair<std::string, int> &key) const {
    return std::hash<std::string>()(key.first) ^
           (static_cast<size_t>(key.second) << 1);
  }
};

using LineKey = std::pair<std::string, int>;

struct RangePassDef {
  struct MetricChoice {
    const char *raw;
    const char *canonical;
  };
  std::vector<MetricChoice> choices;
};

std::mutex g_mutex;
std::vector<TargetLine> g_targets;
std::vector<CounterRecord> g_records;
std::vector<RangePassDef> g_pass_plan;
std::vector<size_t> g_viable_passes;
size_t g_rotation_slot = 0;

std::atomic<bool> g_session_active{false};
std::atomic<bool> g_start_failed{false};
std::atomic<bool> g_failure_reported{false};
std::atomic<bool> g_range_started{false};

bool g_profiler_initialized = false;
bool g_driver_initialized = false;
CUpti_RangeProfiler_Object *g_range_profiler = nullptr;
CUpti_Profiler_Host_Object *g_host_object = nullptr;
std::string g_chip_name;
std::vector<uint8_t> g_counter_availability_image;
std::vector<uint8_t> g_config_image;
std::vector<uint8_t> g_counter_data_image;
std::vector<const char *> g_metric_names;
std::vector<std::string> g_metric_storage;
std::vector<std::string> g_metric_canonical;

int g_device_index = 0;
size_t g_range_index_base = 0;

TargetLine g_window_target;
bool g_window_target_valid = false;

std::unordered_map<LineKey, std::unordered_map<std::string, double>,
                   LineKeyHash>
    g_line_merged_counters;
std::unordered_map<LineKey, std::unordered_map<std::string, double>,
                   LineKeyHash>
    g_line_cumulative_counters;
std::unordered_map<LineKey, std::unordered_map<std::string, double>,
                   LineKeyHash>
    g_published_counters;

std::atomic<bool> g_collection_complete{false};
size_t g_range_flush_count = 0;
std::unordered_map<LineKey, size_t, LineKeyHash> g_bytes_sample_count;
std::unordered_map<LineKey, size_t, LineKeyHash> g_inst_sample_count;
std::unordered_map<LineKey, size_t, LineKeyHash> g_compute_sample_count;

bool cupti_ok(CUptiResult result) { return result == CUPTI_SUCCESS; }

bool nvpa_ok(NVPA_Status status) { return status == NVPA_STATUS_SUCCESS; }

bool metric_is_sum_counter(const std::string &name) {
  if (name.find(".sum") != std::string::npos) {
    return true;
  }
  if (name.find(".avg.") != std::string::npos ||
      name.find(".pct") != std::string::npos ||
      name.find(".ratio") != std::string::npos) {
    return false;
  }
  return false;
}

bool counter_value_valid(const std::string &name, double value) {
  if (!std::isfinite(value)) {
    return false;
  }
  if (metric_is_sum_counter(name)) {
    return value > 0.0;
  }
  if (name.find(".pct") != std::string::npos) {
    return value > 0.0 && value <= 100.0;
  }
  return value > 0.0 && value <= 1000.0;
}

void report_failure(const char *stage, CUptiResult result) {
  if (g_failure_reported.exchange(true)) {
    return;
  }
  const char *err = nullptr;
  cuptiGetResultString(result, &err);
  std::fprintf(stderr, "Scalene: Range profiling failed at %s", stage);
  if (err != nullptr) {
    std::fprintf(stderr, " (%s)", err);
  }
  std::fprintf(stderr, ".\n");
  g_start_failed.store(true);
}

void normalize_path_inplace(std::string &path) {
  for (char &ch : path) {
    if (ch == '\\') {
      ch = '/';
    }
  }
}

void canonicalize_path_for_key(std::string &path) {
  normalize_path_inplace(path);
#if defined(_WIN32)
  for (char &ch : path) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
#endif
}

bool paths_match(const std::string &a, const std::string &b) {
  if (a == b) {
    return true;
  }
  std::string na = a;
  std::string nb = b;
  normalize_path_inplace(na);
  normalize_path_inplace(nb);
  if (na == nb) {
    return true;
  }
  const size_t slash_a = na.find_last_of('/');
  const size_t slash_b = nb.find_last_of('/');
  const std::string base_a =
      slash_a == std::string::npos ? na : na.substr(slash_a + 1);
  const std::string base_b =
      slash_b == std::string::npos ? nb : nb.substr(slash_b + 1);
  return !base_a.empty() && base_a == base_b;
}

LineKey make_line_key(const std::string &filename, int lineno) {
  std::string normalized = filename;
  canonicalize_path_for_key(normalized);
  return LineKey{normalized, lineno};
}

bool line_keys_match(const LineKey &a, const std::string &filename, int lineno) {
  return a.second == lineno && paths_match(a.first, filename);
}

size_t sample_count_for_target(
    const std::unordered_map<LineKey, size_t, LineKeyHash> &counts,
    const TargetLine &target) {
  size_t total = 0;
  for (const auto &entry : counts) {
    if (line_keys_match(entry.first, target.filename, target.lineno)) {
      total += entry.second;
    }
  }
  return total;
}

const std::unordered_map<std::string, double> *
cumulative_counters_for_target(const TargetLine &target) {
  for (const auto &entry : g_line_cumulative_counters) {
    if (line_keys_match(entry.first, target.filename, target.lineno)) {
      return &entry.second;
    }
  }
  return nullptr;
}

bool ensure_cuda_ready(int device_index) {
  if (cudaSetDevice(device_index) != cudaSuccess) {
    return false;
  }
  cudaFree(0);
  const cudaError_t err = cudaGetLastError();
  return err == cudaSuccess || err == cudaErrorInvalidValue;
}

bool get_current_context(CUcontext *ctx) {
  if (ctx == nullptr) {
    return false;
  }
  if (!g_driver_initialized) {
    if (cuInit(0) != CUDA_SUCCESS) {
      return false;
    }
    g_driver_initialized = true;
  }
  *ctx = nullptr;
  return cuCtxGetCurrent(ctx) == CUDA_SUCCESS && *ctx != nullptr;
}

bool load_counter_availability(int device_index) {
  CUpti_PmSampling_GetCounterAvailability_Params params = {
      CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
  params.deviceIndex = device_index;
  if (!cupti_ok(cuptiPmSamplingGetCounterAvailability(&params))) {
    return false;
  }
  g_counter_availability_image.resize(params.counterAvailabilityImageSize);
  params.pCounterAvailabilityImage = g_counter_availability_image.data();
  return cupti_ok(cuptiPmSamplingGetCounterAvailability(&params));
}

void deinit_host_locked() {
  if (g_host_object != nullptr) {
    CUpti_Profiler_Host_Deinitialize_Params deinit = {
        CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    deinit.pHostObject = g_host_object;
    cuptiProfilerHostDeinitialize(&deinit);
    g_host_object = nullptr;
  }
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
}

bool init_host_locked() {
  deinit_host_locked();
  CUpti_Profiler_Host_Initialize_Params host_init = {
      CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
  host_init.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
  host_init.pChipName = g_chip_name.c_str();
  host_init.pCounterAvailabilityImage = g_counter_availability_image.data();
  if (!cupti_ok(cuptiProfilerHostInitialize(&host_init))) {
    return false;
  }
  g_host_object = host_init.pHostObject;
  return true;
}

bool add_metric(CUpti_Profiler_Host_Object *host, const char *raw,
                const char *canonical) {
  CUpti_Profiler_Host_ConfigAddMetrics_Params add = {
      CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  add.pHostObject = host;
  add.ppMetricNames = &raw;
  add.numMetrics = 1;
  if (!cupti_ok(cuptiProfilerHostConfigAddMetrics(&add))) {
    return false;
  }
  g_metric_storage.emplace_back(raw);
  g_metric_canonical.emplace_back(canonical);
  g_metric_names.push_back(g_metric_storage.back().c_str());
  return true;
}

bool build_config_image(CUpti_Profiler_Host_Object *host) {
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

bool configure_single_metric_locked(const char *raw, const char *canonical) {
  if (g_range_profiler == nullptr || raw == nullptr || canonical == nullptr) {
    return false;
  }
  if (!init_host_locked()) {
    return false;
  }
  if (!add_metric(g_host_object, raw, canonical)) {
    return false;
  }
  if (!build_config_image(g_host_object)) {
    return false;
  }
  if (g_metric_names.empty()) {
    return false;
  }

  CUpti_RangeProfiler_GetCounterDataSize_Params size_params = {
      CUpti_RangeProfiler_GetCounterDataSize_Params_STRUCT_SIZE};
  size_params.pRangeProfilerObject = g_range_profiler;
  size_params.pMetricNames = g_metric_names.data();
  size_params.numMetrics = g_metric_names.size();
  size_params.maxNumOfRanges = kMaxProfiledKernelsPerSync;
  size_params.maxNumRangeTreeNodes =
      static_cast<uint32_t>(kMaxProfiledKernelsPerSync);
  if (!cupti_ok(cuptiRangeProfilerGetCounterDataSize(&size_params))) {
    return false;
  }
  g_counter_data_image.assign(size_params.counterDataSize, 0);

  CUpti_RangeProfiler_CounterDataImage_Initialize_Params init = {
      CUpti_RangeProfiler_CounterDataImage_Initialize_Params_STRUCT_SIZE};
  init.pRangeProfilerObject = g_range_profiler;
  init.counterDataSize = g_counter_data_image.size();
  init.pCounterData = g_counter_data_image.data();
  if (!cupti_ok(cuptiRangeProfilerCounterDataImageInitialize(&init))) {
    return false;
  }
  g_range_index_base = 0;

  CUpti_RangeProfiler_SetConfig_Params set_config = {
      CUpti_RangeProfiler_SetConfig_Params_STRUCT_SIZE};
  set_config.pRangeProfilerObject = g_range_profiler;
  set_config.configSize = g_config_image.size();
  set_config.pConfig = g_config_image.data();
  set_config.counterDataImageSize = g_counter_data_image.size();
  set_config.pCounterDataImage = g_counter_data_image.data();
  set_config.range = CUPTI_AutoRange;
  set_config.replayMode = CUPTI_KernelReplay;
  set_config.maxRangesPerPass = kMaxProfiledKernelsPerSync;
  set_config.numNestingLevels = 1;
  set_config.minNestingLevel = 1;
  set_config.passIndex = 0;
  set_config.targetNestingLevel = 1;
  return cupti_ok(cuptiRangeProfilerSetConfig(&set_config));
}

bool configure_pass_locked(size_t pass_index) {
  if (pass_index >= g_pass_plan.size() || g_range_profiler == nullptr) {
    return false;
  }
  for (const RangePassDef::MetricChoice &choice :
       g_pass_plan[pass_index].choices) {
    if (configure_single_metric_locked(choice.raw, choice.canonical)) {
      return true;
    }
  }
  return false;
}

void build_pass_plan_locked() {
  g_pass_plan.clear();
  static const char *kBw =
      "dram__throughput.avg.pct_of_peak_sustained_active";
  static const char *kBwElapsed =
      "dram__throughput.avg.pct_of_peak_sustained_elapsed";
  static const char *kSm =
      "sm__throughput.avg.pct_of_peak_sustained_active";
  static const char *kSmElapsed =
      "sm__throughput.avg.pct_of_peak_sustained_elapsed";
  static const char *kBytes = "dram__bytes.sum";
  static const char *kBytesRead = "dram__bytes_read.sum";
  static const char *kOcc = "sm__warps_active.avg.pct_of_peak_sustained_active";
  static const char *kInstExecuted = "sm__inst_executed_realtime.sum";
  static const char *kInstExecutedSmsp = "smsp__inst_executed.sum";
  static const char *kFfmaSmsp =
      "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum";
  static const char *kFfmaSm =
      "sm__sass_thread_inst_executed_op_ffma_pred_on.sum";
  static const char *kFp32 =
      "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum";
  static const char *kTensor =
      "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active";
  static const char *kTensorAlt =
      "sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_active";

  // Elapsed throughput first (matches Nsight SOL); active as fallback.
  g_pass_plan.push_back(RangePassDef{
      {{kBwElapsed, kBwElapsed}, {kBw, kBw}}});
  g_pass_plan.push_back(
      RangePassDef{{{kBytes, kBytes}, {kBytesRead, kBytes}}});
  // Ada often schedules inst_executed in range mode when sass op counters read 0.
  g_pass_plan.push_back(RangePassDef{{{kInstExecuted, kInstExecuted},
                                      {kInstExecutedSmsp, kInstExecuted},
                                      {kFfmaSmsp, kFfmaSmsp},
                                      {kFfmaSm, kFfmaSmsp},
                                      {kFp32, kFp32}}});
  // Dedicated passes so SM elapsed and tensor core rotate independently.
  g_pass_plan.push_back(RangePassDef{{{kSmElapsed, kSmElapsed}}});
  g_pass_plan.push_back(RangePassDef{{{kSm, kSm}, {kOcc, kOcc}}});
  g_pass_plan.push_back(RangePassDef{{{kTensor, kTensor}, {kTensorAlt, kTensorAlt}}});
}

void build_viable_passes_locked() {
  g_viable_passes.clear();
  for (size_t i = 0; i < g_pass_plan.size(); ++i) {
    if (configure_pass_locked(i)) {
      g_viable_passes.push_back(i);
    }
  }
}

void advance_rotation_locked() {
  if (g_viable_passes.empty()) {
    return;
  }
  g_rotation_slot = (g_rotation_slot + 1) % g_viable_passes.size();
  configure_pass_locked(g_viable_passes[g_rotation_slot]);
}

static const char *kDramBytes = "dram__bytes.sum";
static const char *kInstExecuted = "sm__inst_executed_realtime.sum";
static const char *kFfmaOps =
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum";
static const char *kFp32Ops =
    "smsp__sass_thread_inst_executed_op_fp32_pred_on.sum";
static const char *kDramBwElapsedCanon =
    "dram__throughput.avg.pct_of_peak_sustained_elapsed";
static const char *kSmElapsedCanon =
    "sm__throughput.avg.pct_of_peak_sustained_elapsed";

void merge_counter_maps(
    std::unordered_map<std::string, double> *dest,
    const std::unordered_map<std::string, double> &src) {
  for (const auto &entry : src) {
    if (!counter_value_valid(entry.first, entry.second)) {
      continue;
    }
    if (metric_is_sum_counter(entry.first)) {
      (*dest)[entry.first] += entry.second;
    } else {
      (*dest)[entry.first] = entry.second;
    }
  }
}

void merge_decoded_records_locked() {
  for (const CounterRecord &record : g_records) {
    if (record.counters.empty() || record.lineno <= 0) {
      continue;
    }
    const LineKey key = make_line_key(record.filename, record.lineno);
    auto &merged = g_line_merged_counters[key];
    for (const auto &entry : record.counters) {
      if (!counter_value_valid(entry.first, entry.second)) {
        continue;
      }
      if (metric_is_sum_counter(entry.first)) {
        merged[entry.first] += entry.second;
      } else {
        merged[entry.first] = entry.second;
      }
    }
    merge_counter_maps(&g_line_cumulative_counters[key], record.counters);
    if (record.counters.find(kDramBytes) != record.counters.end()) {
      g_bytes_sample_count[key]++;
    }
    if (record.counters.find(kInstExecuted) != record.counters.end() ||
        record.counters.find(kFfmaOps) != record.counters.end() ||
        record.counters.find(kFp32Ops) != record.counters.end()) {
      g_inst_sample_count[key]++;
    }
    static const char *kSmActive =
        "sm__throughput.avg.pct_of_peak_sustained_active";
    if (record.counters.find(kSmElapsedCanon) != record.counters.end() ||
        record.counters.find(kSmActive) != record.counters.end()) {
      g_compute_sample_count[key]++;
    }
  }
  g_records.clear();
}

void decode_new_ranges_locked() {
  if (g_host_object == nullptr || g_counter_data_image.empty() ||
      g_metric_names.empty() || !g_window_target_valid) {
    return;
  }

  NVPW_CounterData_GetNumRanges_Params num_params = {
      NVPW_CounterData_GetNumRanges_Params_STRUCT_SIZE};
  num_params.pCounterDataImage = g_counter_data_image.data();
  if (!nvpa_ok(NVPW_CounterData_GetNumRanges(&num_params))) {
    return;
  }

  const size_t total_ranges = num_params.numRanges;
  if (total_ranges <= g_range_index_base) {
    return;
  }

  std::vector<double> metric_values(g_metric_names.size());
  for (size_t range_index = g_range_index_base; range_index < total_ranges;
       ++range_index) {
    CUpti_Profiler_Host_EvaluateToGpuValues_Params eval = {
        CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    eval.pHostObject = g_host_object;
    eval.pCounterDataImage = g_counter_data_image.data();
    eval.counterDataImageSize = g_counter_data_image.size();
    eval.ppMetricNames = g_metric_names.data();
    eval.numMetrics = g_metric_names.size();
    eval.rangeIndex = range_index;
    eval.pMetricValues = metric_values.data();
    if (!cupti_ok(cuptiProfilerHostEvaluateToGpuValues(&eval))) {
      continue;
    }
    CounterRecord record;
    record.filename = g_window_target.filename;
    record.lineno = g_window_target.lineno;
    for (size_t i = 0; i < g_metric_canonical.size(); ++i) {
      const double value = metric_values[i];
      if (counter_value_valid(g_metric_canonical[i], value)) {
        record.counters[g_metric_canonical[i]] = value;
      }
    }
    if (!record.counters.empty() && record.lineno > 0) {
      g_records.push_back(std::move(record));
    }
  }
  g_range_index_base = total_ranges;
}

bool range_early_complete_enabled() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_EARLY_COMPLETE");
  if (env == nullptr) {
    return true;
  }
  return env[0] != '\0' && env[0] != '0';
}

bool range_fast_bytes_only() {
  // SCALENE_CUPTI_RANGE_FAST=1 stops after bytes+inst (legacy fast path).
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_FAST");
  if (env == nullptr) {
    return false;
  }
  return env[0] != '\0' && env[0] != '0';
}

size_t range_min_paired_samples() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_MIN_PAIRED");
  if (env != nullptr && env[0] != '\0') {
    const unsigned long value = std::strtoul(env, nullptr, 10);
    if (value >= 1) {
      return static_cast<size_t>(value);
    }
  }
  return 4;
}

size_t range_min_flushes_locked() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_MIN_FLUSHES");
  if (env != nullptr && env[0] != '\0') {
    const unsigned long value = std::strtoul(env, nullptr, 10);
    if (value >= 1) {
      return static_cast<size_t>(value);
    }
  }
  const size_t passes = std::max(g_viable_passes.size(), size_t{1});
  return std::max(passes * 2, size_t{8});
}

bool all_targets_paired_samples_ready_locked() {
  const size_t min_paired = range_min_paired_samples();
  for (const TargetLine &target : g_targets) {
    if (sample_count_for_target(g_bytes_sample_count, target) < min_paired ||
        sample_count_for_target(g_inst_sample_count, target) < min_paired) {
      return false;
    }
  }
  return !g_targets.empty();
}

bool all_targets_compute_ready_locked() {
  const size_t min_paired = range_min_paired_samples();
  for (const TargetLine &target : g_targets) {
    if (sample_count_for_target(g_compute_sample_count, target) < min_paired) {
      return false;
    }
  }
  return !g_targets.empty();
}

size_t range_max_flushes_for_compute() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_MAX_FLUSHES");
  if (env != nullptr && env[0] != '\0') {
    const unsigned long value = std::strtoul(env, nullptr, 10);
    if (value >= 1) {
      return static_cast<size_t>(value);
    }
  }
  const size_t passes = std::max(g_viable_passes.size(), size_t{1});
  const size_t min_flushes = range_min_flushes_locked();
  // Ada rotates one metric group per flush; allow several full rotations so
  // SM-elapsed and tensor passes collect min_paired samples on dense GEMM.
  return std::max(min_flushes + passes * 8, size_t{48});
}

bool merged_line_has_ai_core(
    const std::unordered_map<std::string, double> &counters) {
  auto has_positive = [&](const char *key) -> bool {
    const auto it = counters.find(key);
    return it != counters.end() && it->second > 0.0;
  };
  if (!has_positive(kDramBytes)) {
    return false;
  }
  return has_positive(kInstExecuted) || has_positive(kFfmaOps) ||
         has_positive(kFp32Ops);
}

bool all_targets_ai_core_satisfied_locked() {
  if (g_targets.empty()) {
    return false;
  }
  for (const TargetLine &target : g_targets) {
    const std::unordered_map<std::string, double> *counters =
        cumulative_counters_for_target(target);
    if (counters == nullptr || !merged_line_has_ai_core(*counters)) {
      return false;
    }
  }
  return true;
}

bool merged_line_has_bound_pair(
    const std::unordered_map<std::string, double> &counters) {
  auto has_positive = [&](const char *key) -> bool {
    const auto it = counters.find(key);
    return it != counters.end() && it->second > 0.0;
  };
  return has_positive(kSmElapsedCanon) && has_positive(kDramBwElapsedCanon);
}

bool all_targets_bound_pair_ready_locked() {
  if (g_targets.empty()) {
    return false;
  }
  for (const TargetLine &target : g_targets) {
    const std::unordered_map<std::string, double> *counters =
        cumulative_counters_for_target(target);
    if (counters == nullptr || !merged_line_has_bound_pair(*counters)) {
      return false;
    }
  }
  return true;
}

bool range_wait_for_bound_enabled() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_WAIT_FOR_BOUND");
  if (env == nullptr) {
    return false;
  }
  return env[0] != '\0' && env[0] != '0';
}

size_t range_max_flushes_for_bound() {
  const char *env = std::getenv("SCALENE_CUPTI_RANGE_MAX_FLUSHES");
  if (env != nullptr && env[0] != '\0') {
    const unsigned long value = std::strtoul(env, nullptr, 10);
    if (value >= 1) {
      return static_cast<size_t>(value);
    }
  }
  const size_t min_flushes = range_min_flushes_locked();
  return std::max(min_flushes * 2, size_t{16});
}

void maybe_mark_collection_complete_locked() {
  if (g_collection_complete.load() || !range_early_complete_enabled()) {
    return;
  }
  if (g_range_flush_count < range_min_flushes_locked()) {
    return;
  }
  if (!all_targets_ai_core_satisfied_locked()) {
    return;
  }
  if (!all_targets_paired_samples_ready_locked()) {
    return;
  }
  // Default: also collect compute/tensor pass (pass 4). SCALENE_CUPTI_RANGE_FAST=1
  // restores bytes+inst-only early complete. WAIT_FOR_BOUND waits for elapsed bound.
  if (!range_fast_bytes_only() && !range_wait_for_bound_enabled()) {
    if (!all_targets_compute_ready_locked()) {
      if (g_range_flush_count < range_max_flushes_for_compute()) {
        return;
      }
    }
  }
  if (range_wait_for_bound_enabled()) {
    const bool bound_ready = all_targets_bound_pair_ready_locked();
    if (!bound_ready && g_range_flush_count < range_max_flushes_for_bound()) {
      return;
    }
    if (g_collection_complete.exchange(true)) {
      return;
    }
    if (bound_ready) {
      std::fprintf(
          stderr,
          "Scalene: Range exact counters ready (bytes+inst+elapsed bound); "
          "Activity-only for remainder.\n");
    } else {
      std::fprintf(
          stderr,
          "Scalene: Range exact counters ready (bytes+inst; bound pair "
          "incomplete after %zu flushes); Activity-only for remainder.\n",
          g_range_flush_count);
    }
    return;
  }
  if (g_collection_complete.exchange(true)) {
    return;
  }
  if (range_fast_bytes_only()) {
    std::fprintf(
        stderr,
        "Scalene: Range exact counters ready (bytes+inst); Activity-only for "
        "remainder.\n");
  } else if (all_targets_compute_ready_locked()) {
    std::fprintf(
        stderr,
        "Scalene: Range exact counters ready (bytes+inst+compute); "
        "Activity-only for remainder.\n");
  } else {
    std::fprintf(
        stderr,
        "Scalene: Range exact counters ready (bytes+inst; compute pass "
        "incomplete after %zu flushes); Activity-only for remainder.\n",
        g_range_flush_count);
  }
}

bool stop_decode_pass_locked() {
  if (!g_range_started.load()) {
    return false;
  }
  CUpti_RangeProfiler_Stop_Params stop = {
      CUpti_RangeProfiler_Stop_Params_STRUCT_SIZE};
  stop.pRangeProfilerObject = g_range_profiler;
  if (!cupti_ok(cuptiRangeProfilerStop(&stop))) {
    report_failure("cuptiRangeProfilerStop", CUPTI_ERROR_UNKNOWN);
    g_range_started.store(false);
    return false;
  }
  g_range_started.store(false);

  CUpti_RangeProfiler_DecodeData_Params decode = {
      CUpti_RangeProfiler_DecodeData_Params_STRUCT_SIZE};
  decode.pRangeProfilerObject = g_range_profiler;
  if (!cupti_ok(cuptiRangeProfilerDecodeData(&decode))) {
    report_failure("cuptiRangeProfilerDecodeData", CUPTI_ERROR_UNKNOWN);
    return false;
  }
  decode_new_ranges_locked();
  merge_decoded_records_locked();
  return true;
}

bool start_range_locked() {
  if (g_range_profiler == nullptr) {
    return false;
  }
  CUpti_RangeProfiler_Start_Params start = {
      CUpti_RangeProfiler_Start_Params_STRUCT_SIZE};
  start.pRangeProfilerObject = g_range_profiler;
  if (!cupti_ok(cuptiRangeProfilerStart(&start))) {
    report_failure("cuptiRangeProfilerStart", CUPTI_ERROR_UNKNOWN);
    return false;
  }
  g_range_started.store(true);
  return true;
}

void publish_merged_counters_locked() {
  g_published_counters = g_line_merged_counters;
  g_line_merged_counters.clear();
}

bool begin_session_locked(int device_index) {
  if (!ensure_cuda_ready(device_index)) {
    return false;
  }
  g_device_index = device_index;

  CUcontext ctx = nullptr;
  if (!get_current_context(&ctx)) {
    std::fputs("Scalene: Range profiling needs an active CUDA context.\n",
               stderr);
    g_start_failed.store(true);
    return false;
  }

  if (!g_profiler_initialized) {
    CUpti_Profiler_Initialize_Params profiler_init = {
        CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    const CUptiResult init_result = cuptiProfilerInitialize(&profiler_init);
    if (!cupti_ok(init_result)) {
      report_failure("cuptiProfilerInitialize", init_result);
      return false;
    }
    g_profiler_initialized = true;
  }

  CUpti_RangeProfiler_Enable_Params enable = {
      CUpti_RangeProfiler_Enable_Params_STRUCT_SIZE};
  enable.ctx = ctx;
  const CUptiResult enable_result = cuptiRangeProfilerEnable(&enable);
  if (!cupti_ok(enable_result)) {
    report_failure("cuptiRangeProfilerEnable", enable_result);
    g_start_failed.store(true);
    return false;
  }
  g_range_profiler = enable.pRangeProfilerObject;

  CUpti_Device_GetChipName_Params chip = {
      CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  chip.deviceIndex = device_index;
  if (!cupti_ok(cuptiDeviceGetChipName(&chip))) {
    report_failure("cuptiDeviceGetChipName", CUPTI_ERROR_UNKNOWN);
    return false;
  }
  g_chip_name = chip.pChipName;

  if (!load_counter_availability(device_index)) {
    std::fputs(
        "Scalene: Range profiling unavailable (counter availability / "
        "privileges).\n",
        stderr);
    g_start_failed.store(true);
    return false;
  }

  build_pass_plan_locked();
  build_viable_passes_locked();
  if (g_viable_passes.empty()) {
    std::fputs("Scalene: Range profiling failed to configure metrics.\n", stderr);
    g_start_failed.store(true);
    return false;
  }
  g_rotation_slot = 0;
  configure_pass_locked(g_viable_passes[0]);

  g_session_active.store(true);
  g_range_index_base = 0;
  g_range_started.store(false);
  g_window_target_valid = false;
  g_line_merged_counters.clear();
  g_line_cumulative_counters.clear();
  g_bytes_sample_count.clear();
  g_inst_sample_count.clear();
  g_compute_sample_count.clear();
  g_compute_sample_count.clear();
  g_range_flush_count = 0;
  g_collection_complete.store(false);
  return true;
}

void flush_locked() {
  if (g_collection_complete.load()) {
    return;
  }
  if (!g_session_active.load() || g_range_profiler == nullptr) {
    return;
  }
  if (!g_range_started.load()) {
    return;
  }

  if (stop_decode_pass_locked()) {
    g_range_flush_count++;
  }
  maybe_mark_collection_complete_locked();
  publish_merged_counters_locked();
  g_window_target_valid = false;
  if (g_collection_complete.load()) {
    return;
  }
  advance_rotation_locked();
}

void shutdown_locked() {
  flush_locked();
  g_published_counters.clear();
  g_line_merged_counters.clear();
  if (g_range_profiler != nullptr) {
    CUpti_RangeProfiler_Disable_Params disable = {
        CUpti_RangeProfiler_Disable_Params_STRUCT_SIZE};
    disable.pRangeProfilerObject = g_range_profiler;
    cuptiRangeProfilerDisable(&disable);
    g_range_profiler = nullptr;
  }
  g_session_active.store(false);
  g_range_started.store(false);
  g_window_target_valid = false;
  g_pass_plan.clear();
  g_viable_passes.clear();
  g_rotation_slot = 0;
  g_collection_complete.store(false);

  deinit_host_locked();
  g_config_image.clear();
  g_counter_data_image.clear();
  if (g_profiler_initialized) {
    CUpti_Profiler_DeInitialize_Params profiler_deinit = {
        CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
    cuptiProfilerDeInitialize(&profiler_deinit);
    g_profiler_initialized = false;
    g_chip_name.clear();
    g_counter_availability_image.clear();
  }
}

}  // namespace

void set_targets(const std::vector<std::pair<std::string, int>> &targets) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_targets.clear();
  g_targets.reserve(std::min(targets.size(), kMaxRangeTargets));
  for (const auto &entry : targets) {
    if (g_targets.size() >= kMaxRangeTargets) {
      break;
    }
    TargetLine line;
    line.filename = entry.first;
    line.lineno = entry.second;
    canonicalize_path_for_key(line.filename);
    g_targets.push_back(std::move(line));
  }
}

bool line_is_targeted(const std::string &filename, int lineno) {
  std::lock_guard<std::mutex> lock(g_mutex);
  for (const TargetLine &target : g_targets) {
    if (target.lineno == lineno && paths_match(target.filename, filename)) {
      return true;
    }
  }
  return false;
}

bool ensure_session(int device_index) {
  if (g_start_failed.load()) {
    return false;
  }
  if (g_session_active.load()) {
    return true;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_session_active.load() || g_start_failed.load()) {
    return g_session_active.load();
  }
  return begin_session_locked(device_index);
}

void note_pending_kernel(const std::string &filename, int lineno) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_range_started.load()) {
    g_window_target.filename = filename;
    g_window_target.lineno = lineno;
    canonicalize_path_for_key(g_window_target.filename);
    g_window_target_valid = true;
  }
}

void on_target_launch(int device_index) {
  if (g_start_failed.load() || g_collection_complete.load()) {
    return;
  }
  if (!ensure_session(device_index)) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_range_started.load()) {
    return;
  }
  start_range_locked();
}

void on_sync(int /*device_index*/) {
  std::lock_guard<std::mutex> lock(g_mutex);
  flush_locked();
}

void begin_attach_batch() {}

void end_attach_batch() {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_published_counters.clear();
}

void attach_counters(const std::string &filename, int lineno,
                     uint64_t /*start_ns*/,
                     std::unordered_map<std::string, double> &out) {
  std::lock_guard<std::mutex> lock(g_mutex);
  for (const auto &entry : g_published_counters) {
    if (!line_keys_match(entry.first, filename, lineno)) {
      continue;
    }
    for (const auto &metric : entry.second) {
      if (counter_value_valid(metric.first, metric.second)) {
        out[metric.first] = metric.second;
      }
    }
    return;
  }
}

void stop() {
  std::lock_guard<std::mutex> lock(g_mutex);
  shutdown_locked();
  g_records.clear();
  g_published_counters.clear();
  g_line_merged_counters.clear();
  g_line_cumulative_counters.clear();
  g_bytes_sample_count.clear();
  g_inst_sample_count.clear();
  g_compute_sample_count.clear();
  g_range_flush_count = 0;
  g_collection_complete.store(false);
  g_range_index_base = 0;
}

bool is_active() { return g_session_active.load(); }

bool start_failed() { return g_start_failed.load(); }

bool has_samples() {
  std::lock_guard<std::mutex> lock(g_mutex);
  return !g_records.empty() || !g_published_counters.empty() ||
         !g_line_merged_counters.empty();
}

bool collection_complete() { return g_collection_complete.load(); }

std::vector<RangeLineCounters> export_merged_line_counters() {
  std::lock_guard<std::mutex> lock(g_mutex);
  std::vector<RangeLineCounters> out;
  out.reserve(g_targets.size());
  for (const TargetLine &target : g_targets) {
    const std::unordered_map<std::string, double> *counters =
        cumulative_counters_for_target(target);
    if (counters == nullptr || counters->empty()) {
      continue;
    }
    RangeLineCounters row;
    row.filename = target.filename;
    row.lineno = target.lineno;
    row.counters = *counters;
    row.bytes_replay_count = sample_count_for_target(g_bytes_sample_count, target);
    row.inst_replay_count = sample_count_for_target(g_inst_sample_count, target);
    out.push_back(std::move(row));
  }
  return out;
}

}  // namespace scalene_cupti_range
