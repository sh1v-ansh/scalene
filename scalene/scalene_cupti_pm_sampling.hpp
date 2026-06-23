#ifndef SCALENE_CUPTI_PM_SAMPLING_HPP
#define SCALENE_CUPTI_PM_SAMPLING_HPP

#include <cstdint>
#include <string>
#include <unordered_map>

// PM Sampling collects GPU hardware counters at periodic intervals. This module
// wraps the CUPTI PM Sampling and Host Profiling APIs so the main backend can
// attach counter values to each finished kernel based on timestamp overlap.

namespace scalene_cupti_pm {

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

bool is_active();

}  // namespace scalene_cupti_pm

#endif
