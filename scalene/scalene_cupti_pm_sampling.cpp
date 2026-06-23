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
#include <cmath>
#include <cstdio>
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
const char *kSyncStallCandidates[] = {
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    nullptr,
};

const MetricSlot kMetricSlots[] = {
    // AD104 usually fits one counter group; prefer throughput % for BW/F columns.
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

bool try_add_metric(CUpti_Profiler_Host_Object *host, const char *metric) {
  CUpti_Profiler_Host_ConfigAddMetrics_Params add = {
      CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
  add.pHostObject = host;
  add.ppMetricNames = &metric;
  add.numMetrics = 1;
  return cupti_ok(cuptiProfilerHostConfigAddMetrics(&add));
}

bool add_metric_slot(CUpti_Profiler_Host_Object *host, const MetricSlot &slot) {
  bool any = false;
  for (const char *const *candidate = slot.candidates; *candidate != nullptr;
       ++candidate) {
    if (!try_add_metric(host, *candidate)) {
      continue;
    }
    g_metric_storage.emplace_back(*candidate);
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
size_t g_processed_sample_count = 0;
// Activity and PM timestamps can use different epochs; calibrate once per session.
int64_t g_timestamp_offset = 0;
bool g_offset_calibrated = false;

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
    return false;
  }
  CUpti_Profiler_Host_Object *host = host_init.pHostObject;
  const bool ok = populate(host, arg) && try_build_config(host);
  deinit_host_object(host);
  return ok;
}

bool create_config_image() {
  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
  // Single-metric configs first: multi-metric images can pass GetConfigImage but
  // fail SetConfig with NOT_SUPPORTED (multi-pass scheduling on AD104).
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

void shutdown_locked() {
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

  CUpti_Profiler_DeInitialize_Params profiler_deinit = {
      CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
  cuptiProfilerDeInitialize(&profiler_deinit);

  g_config_image.clear();
  g_counter_data_image.clear();
  g_counter_availability_image.clear();
  g_metric_names.clear();
  g_metric_storage.clear();
  g_metric_canonical.clear();
  g_chip_name.clear();
  g_active.store(false);
  g_timestamp_offset = 0;
  g_offset_calibrated = false;
}

}  // namespace

bool start(int device_index) {
  if (g_active.load()) {
    return true;
  }
  if (g_pm_start_failed.load()) {
    return false;
  }
  if (!ensure_cuda_ready(device_index)) {
    report_pm_start_failure("cuda context", CUPTI_SUCCESS);
    g_pm_start_failed.store(true);
    return false;
  }

  CUpti_Profiler_Initialize_Params profiler_init = {
      CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
  const CUptiResult profiler_init_result = cuptiProfilerInitialize(&profiler_init);
  if (!cupti_ok(profiler_init_result)) {
    report_pm_start_failure("cuptiProfilerInitialize", profiler_init_result);
    g_pm_start_failed.store(true);
    return false;
  }

  CUpti_Device_GetChipName_Params chip = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
  chip.deviceIndex = device_index;
  if (!cupti_ok(cuptiDeviceGetChipName(&chip))) {
    CUpti_Profiler_DeInitialize_Params deinit = {
        CUpti_Profiler_DeInitialize_Params_STRUCT_SIZE};
    cuptiProfilerDeInitialize(&deinit);
    return false;
  }
  g_chip_name = chip.pChipName;

  if (!load_counter_availability(device_index)) {
    shutdown_locked();
    g_pm_start_failed.store(true);
    return false;
  }

  const size_t max_slots = sizeof(kMetricSlots) / sizeof(kMetricSlots[0]);
  auto try_start_with_config =
      [&](bool (*populate)(CUpti_Profiler_Host_Object *, size_t),
          size_t arg) -> bool {
        if (!build_config_image_with(populate, arg)) {
          return false;
        }
        if (!init_host_object()) {
          reset_pm_for_config_retry();
          return false;
        }

        CUpti_PmSampling_Enable_Params enable = {
            CUpti_PmSampling_Enable_Params_STRUCT_SIZE};
        enable.deviceIndex = device_index;
        const CUptiResult enable_result = cuptiPmSamplingEnable(&enable);
        if (!cupti_ok(enable_result)) {
          report_pm_start_failure("cuptiPmSamplingEnable", enable_result);
          reset_pm_for_config_retry();
          return false;
        }
        g_pm_sampler = enable.pPmSamplingObject;

        if (!try_set_pm_config(device_index)) {
          reset_pm_for_config_retry();
          return false;
        }
        if (!init_counter_data_image()) {
          reset_pm_for_config_retry();
          return false;
        }

        CUpti_PmSampling_Start_Params start_params = {
            CUpti_PmSampling_Start_Params_STRUCT_SIZE};
        start_params.pPmSamplingObject = g_pm_sampler;
        const CUptiResult start_result = cuptiPmSamplingStart(&start_params);
        if (!cupti_ok(start_result)) {
          report_pm_start_failure("cuptiPmSamplingStart", start_result);
          reset_pm_for_config_retry();
          return false;
        }
        return true;
      };

  bool started = false;
  for (size_t slot_index = 0; slot_index < max_slots; ++slot_index) {
    if (try_start_with_config(populate_single_slot, slot_index)) {
      started = true;
      break;
    }
  }
  if (!started) {
    for (size_t num_slots = max_slots; num_slots >= 2; --num_slots) {
      if (try_start_with_config(populate_metrics, num_slots)) {
        started = true;
        break;
      }
    }
  }
  if (!started) {
    report_pm_start_failure("cuptiPmSamplingSetConfig", CUPTI_ERROR_NOT_SUPPORTED);
    shutdown_locked();
    g_pm_start_failed.store(true);
    return false;
  }

  g_pm_failure_reported.store(false);

  std::fprintf(stderr, "Scalene: PM Sampling active (%zu metric",
               g_metric_canonical.size());
  for (const std::string &name : g_metric_canonical) {
    std::fprintf(stderr, ", %s", name.c_str());
  }
  std::fputs(").\n", stderr);

  g_active.store(true);
  g_timestamp_offset = 0;
  g_offset_calibrated = false;
  return true;
}

void stop() {
  if (!g_active.load()) {
    return;
  }
  // Stop collection first, then decode any records still in the HW buffer.
  if (g_pm_sampler != nullptr) {
    CUpti_PmSampling_Stop_Params stop_params = {
        CUpti_PmSampling_Stop_Params_STRUCT_SIZE};
    stop_params.pPmSamplingObject = g_pm_sampler;
    cuptiPmSamplingStop(&stop_params);
  }
  flush();
  shutdown_locked();
  std::lock_guard<std::mutex> lock(g_samples_mutex);
  g_samples.clear();
  g_processed_sample_count = 0;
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

void calibrate_timestamp_offset(uint64_t kernel_start_ns) {
  if (g_offset_calibrated || g_samples.empty()) {
    return;
  }
  // Align the first kernel window to the nearest PM sample start.
  uint64_t nearest = g_samples[0].start_ns;
  uint64_t best_delta = (kernel_start_ns > nearest)
                            ? (kernel_start_ns - nearest)
                            : (nearest - kernel_start_ns);
  for (const SampleMetrics &sample : g_samples) {
    const uint64_t delta = (kernel_start_ns > sample.start_ns)
                               ? (kernel_start_ns - sample.start_ns)
                               : (sample.start_ns - kernel_start_ns);
    if (delta < best_delta) {
      best_delta = delta;
      nearest = sample.start_ns;
    }
  }
  g_timestamp_offset =
      static_cast<int64_t>(kernel_start_ns) - static_cast<int64_t>(nearest);
  g_offset_calibrated = true;
}

void counters_for_window(uint64_t start_ns, uint64_t end_ns,
                         std::unordered_map<std::string, double> &out) {
  if (start_ns >= end_ns) {
    return;
  }

  std::lock_guard<std::mutex> lock(g_samples_mutex);
  if (g_samples.empty()) {
    return;
  }
  calibrate_timestamp_offset(start_ns);

  const int64_t adj_start =
      static_cast<int64_t>(start_ns) - g_timestamp_offset;
  const int64_t adj_end = static_cast<int64_t>(end_ns) - g_timestamp_offset;
  if (adj_end <= adj_start) {
    return;
  }

  std::unordered_map<std::string, double> rate_weight;

  for (const SampleMetrics &sample : g_samples) {
    if (sample.end_ns <= sample.start_ns) {
      continue;
    }
    const uint64_t overlap_start =
        std::max(static_cast<uint64_t>(adj_start), sample.start_ns);
    const uint64_t overlap_end =
        std::min(static_cast<uint64_t>(adj_end), sample.end_ns);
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

  for (auto &entry : out) {
    const auto weight_it = rate_weight.find(entry.first);
    if (weight_it != rate_weight.end() && weight_it->second > 0.0) {
      entry.second /= weight_it->second;
    }
  }
}

bool is_active() { return g_active.load(); }

}  // namespace scalene_cupti_pm
