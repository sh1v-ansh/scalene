#ifndef SCALENE_CUPTI_PM_SAMPLING_HPP

#define SCALENE_CUPTI_PM_SAMPLING_HPP



#include <cstdint>

#include <string>

#include <unordered_map>



// PM Sampling collects GPU hardware counters at periodic intervals. This module

// wraps the CUPTI PM Sampling and Host Profiling APIs so the main backend can

// attach counter values to each finished kernel based on timestamp overlap.



namespace scalene_cupti_pm {



enum class PmMode : int {

  SAMPLED = 0,

  MULTIPASS = 1,

  RANGE = 2,

};



// Must stay in sync with kMetricSlots[] in scalene_cupti_pm_sampling.cpp.

enum class MetricSlot : int {

  DRAM_BW_PCT = 0,

  SM_THROUGHPUT_PCT = 1,

  TENSOR_CORE_PCT = 2,

  DRAM_BYTES = 3,

  FFMA_OPS = 4,

  OCCUPANCY = 5,

  SYNC_STALL = 6,

  FP32_OPS = 7,

  METRIC_SLOT_COUNT = 8,

};



// Start PM Sampling on the given CUDA device. Returns false if the toolkit does

// not support PM Sampling or no requested counters are available.

bool start(int device_index);



// Stop PM Sampling and release profiler resources.

void stop();



// Pull newly completed PM samples from the driver and evaluate counter values.

void flush();



// Sum counter values from PM samples whose time windows overlap [start_ns,

// end_ns]. Used to approximate per-kernel hardware metrics.

void counters_for_window(

    uint64_t start_ns, uint64_t end_ns,

    std::unordered_map<std::string, double> &out);



// Reset epoch calibration (call before attaching counters to a new batch).

void reset_timestamp_calibration();



// Seed calibration from a kernel start timestamp (usually the longest kernel).

void prepare_calibration_anchor(uint64_t kernel_start_ns);



bool is_active();



// True after a permanent PM start failure (e.g. insufficient privileges).

bool start_failed();



void set_pm_mode(PmMode mode);

PmMode pm_mode();



// Preferred metric slot for single-pass mode (-1 = auto / first working slot).

void set_preferred_slot(int slot_index);

int preferred_slot();



// Multi-pass: rotate to the next metric config if the interval elapsed.

void maybe_rotate_multipass(int device_index);



// True once the first multi-pass PM session has started (blocks kernel relaunch).

bool multipass_session_active();



// Multi-pass: flush and archive the active pass (call before final attach).

void finalize_multipass();



// True when archived or live PM samples exist (even if sampling is inactive).

bool has_pm_samples();



// Track Activity API timestamps seen while the current PM pass is active.

void note_activity_timestamp(uint64_t activity_ns);



}  // namespace scalene_cupti_pm



#endif

