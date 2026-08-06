#ifndef SCALENE_CUPTI_RANGE_HPP
#define SCALENE_CUPTI_RANGE_HPP

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace scalene_cupti_range {

struct KernelLine {
  std::string filename;
  int lineno = 0;
};

// Replace range targets (absolute/normalized paths + 1-based line numbers).
void set_targets(const std::vector<std::pair<std::string, int>> &targets);

bool line_is_targeted(const std::string &filename, int lineno);

// Session lifecycle (mutually exclusive with PM Sampling).
bool ensure_session(int device_index);
void on_target_launch(int device_index);
void note_pending_kernel(const std::string &filename, int lineno);
void on_sync(int device_index);

// Published counters from the latest flush; cleared after attach batch.
void begin_attach_batch();
void end_attach_batch();

// Attach exact counters collected for this kernel (no overlap math).
void attach_counters(
    const std::string &filename, int lineno, uint64_t start_ns,
    std::unordered_map<std::string, double> &out);

void stop();

bool is_active();
bool start_failed();
bool has_samples();
bool collection_complete();

struct RangeLineCounters {
  std::string filename;
  int lineno = 0;
  std::unordered_map<std::string, double> counters;
  size_t bytes_replay_count = 0;
  size_t inst_replay_count = 0;
};

std::vector<RangeLineCounters> export_merged_line_counters();

}  // namespace scalene_cupti_range

#endif
