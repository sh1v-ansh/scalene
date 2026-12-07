// Native backend that collects per-line GPU kernel timing via NVIDIA CUPTI.
//
// Two CUPTI mechanisms work together:
//   1. Callback API — fires on the CPU when a CUDA kernel is launched (and when
//      cudaDeviceSynchronize is called). At launch time we read the current
//      Python stack and store [correlation_id -> source line] in a map.
//   2. Activity API — records when each kernel finishes on the GPU, including
//      the same correlation_id and the kernel runtime. We match the ID back to
//      the stored line and enqueue a completed record for Python to drain.
//   3. PM Sampling API — periodic hardware counters, matched to kernel time
//      windows when Python drains (see attach_pm_counters).
//
// Compiled only when CUDA/CUPTI is found at install time (see setup.py).

#include <Python.h>

#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>

#include "scalene_cupti_pm_sampling.hpp"
#include "scalene_cupti_range.hpp"

#include <frameobject.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr size_t kActivityBufferBytes = 1024 * 1024;

struct SourceLine {
  std::string filename;
  int lineno;
  std::string attribution = "python_stack";
};

// Python framework hooks explicitly propagate context to the launching thread.
// A shared session flag invalidates contexts even if backward raises on a worker.
struct SourceContext {
  SourceLine line;
  std::shared_ptr<std::atomic<bool>> session;
};
using SourceSession = std::shared_ptr<std::atomic<bool>>;
thread_local std::vector<SourceContext> g_source_contexts;
constexpr const char *kSourceSession = "scalene.cupti.source_session";

struct CompletedKernel {
  std::string filename;
  int lineno;
  int device_id;
  uint64_t start_ns;
  uint64_t end_ns;
  uint64_t duration_ns;
  std::string name;
  std::string attribution;
  uint32_t grid_x = 0;
  uint32_t grid_y = 0;
  uint32_t grid_z = 0;
  uint32_t block_x = 0;
  uint32_t block_y = 0;
  uint32_t block_z = 0;
  std::unordered_map<std::string, double> counters;
};

std::atomic<bool> g_profiling{false};
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_pm_enabled{true};

CUpti_SubscriberHandle g_subscriber = nullptr;
std::mutex g_buffer_mutex;
std::vector<std::unique_ptr<uint8_t[]>> g_free_activity_buffers;
std::atomic<uint64_t> g_activity_records{0};
std::atomic<uint64_t> g_unmatched_records{0};
std::atomic<uint64_t> g_dropped_records{0};

std::mutex g_correlation_mutex;
std::unordered_map<uint32_t, SourceLine> g_correlation_map;

std::mutex g_completed_mutex;
std::vector<CompletedKernel> g_completed_kernels;

std::mutex g_sync_mutex;
std::vector<SourceLine> g_sync_events;

// CUDA device index seen on recent kernel activity (for PM start/rotate).
static std::atomic<int> g_tracked_pm_device{-1};

static int pm_device_index() {
  const int device = g_tracked_pm_device.load();
  return device >= 0 ? device : 0;
}

// ---------------------------------------------------------------------------
// Python line attribution
// ---------------------------------------------------------------------------

#if PY_VERSION_HEX < 0x03090000
inline PyFrameObject *PyThreadState_GetFrame(PyThreadState *thread_state) {
  if (thread_state != nullptr && thread_state->frame != nullptr &&
      thread_state->frame->ob_base.ob_base.ob_refcnt > 0) {
    Py_XINCREF(thread_state->frame);
    return thread_state->frame;
  }
  return nullptr;
}
#endif

static bool frame_should_be_skipped(const char *filename) {
  if (filename == nullptr || filename[0] == '\0') {
    return true;
  }
  if (filename[0] == '<') {
    return true;
  }
  // Skip Scalene package modules, not every path that happens to contain the
  // substring "scalene" (e.g. this repo's test/ directory lives under
  // .../scalene/test/).
  if (std::strstr(filename, "site-packages\\scalene\\") != nullptr ||
      std::strstr(filename, "site-packages/scalene/") != nullptr ||
      std::strstr(filename, "dist-packages/scalene/") != nullptr ||
      std::strstr(filename, "\\scalene\\scalene\\") != nullptr ||
      std::strstr(filename, "/scalene/scalene/") != nullptr) {
    return true;
  }
  return false;
}

// Return the innermost Python source line that is not Scalene internals.
static bool is_library_frame(const char *filename) {
  if (filename == nullptr || filename[0] == '\0') {
    return true;
  }
  // Prefer the user's script over frames inside installed packages.
  if (std::strstr(filename, "site-packages") != nullptr ||
      std::strstr(filename, "dist-packages") != nullptr) {
    return true;
  }
  if (std::strstr(filename, "Lib\\site-packages") != nullptr ||
      std::strstr(filename, "Lib/site-packages") != nullptr) {
    return true;
  }
  return false;
}

static bool is_harness_frame(const char *filename) {
  if (filename == nullptr) {
    return true;
  }
  return std::strstr(filename, "runpy.py") != nullptr ||
         std::strstr(filename, "_pytest") != nullptr ||
         std::strstr(filename, "\\pytest\\") != nullptr ||
         std::strstr(filename, "/pytest/") != nullptr ||
         std::strstr(filename, "unittest") != nullptr;
}

static bool frame_is_attributable(const char *filename) {
  return !frame_should_be_skipped(filename) && !is_library_frame(filename) &&
         !is_harness_frame(filename);
}

static bool walk_frame_stack(PyFrameObject *frame, std::string &filename,
                             int &lineno) {
  while (frame != nullptr) {
#if PY_VERSION_HEX >= 0x03090000
    PyCodeObject *code = PyFrame_GetCode(frame);
#else
    PyCodeObject *code = frame->f_code;
    Py_INCREF(code);
#endif
    if (code == nullptr) {
      break;
    }

    PyObject *filename_obj = PyUnicode_AsASCIIString(code->co_filename);
    if (filename_obj != nullptr) {
      const char *fname = PyBytes_AsString(filename_obj);
      if (fname != nullptr && frame_is_attributable(fname)) {
        filename = fname;
#if PY_VERSION_HEX >= 0x030B0000
        int line = PyFrame_GetLineNumber(frame);
        if (line < 0) {
          line = code->co_firstlineno;
        }
        lineno = line;
#else
        lineno = PyFrame_GetLineNumber(frame);
#endif
        Py_DECREF(filename_obj);
        Py_DECREF(code);
#if PY_VERSION_HEX >= 0x03090000
        Py_DECREF(frame);
#else
        Py_DECREF(frame);
#endif
        return true;
      }
      Py_DECREF(filename_obj);
    }
    Py_DECREF(code);

#if PY_VERSION_HEX >= 0x03090000
    PyFrameObject *back = PyFrame_GetBack(frame);
    Py_DECREF(frame);
    frame = back;
#else
    PyFrameObject *back = frame->f_back;
    Py_INCREF(back);
    Py_DECREF(frame);
    frame = back;
#endif
  }

  if (frame != nullptr) {
    Py_DECREF(frame);
  }
  return false;
}

static bool get_location_from_thread(PyThreadState *thread_state,
                                     std::string &filename, int &lineno) {
  if (thread_state == nullptr) {
    return false;
  }
  PyFrameObject *frame = PyThreadState_GetFrame(thread_state);
  if (frame == nullptr) {
    return false;
  }
  return walk_frame_stack(frame, filename, lineno);
}

static bool get_python_location(std::string &filename, int &lineno,
                                bool &other_thread) {
  if (!Py_IsInitialized()) {
    return false;
  }

  PyGILState_STATE gil = PyGILState_Ensure();

  bool found = false;
  PyThreadState *current = PyGILState_GetThisThreadState();
  if (get_location_from_thread(current, filename, lineno)) {
    found = true;
  }

  // CUPTI callbacks often run on CUDA driver threads with no Python stack.
  // Walk every interpreter thread (main thread first) to find the frame that
  // launched the kernel.
  if (!found) {
    PyInterpreterState *interp = PyInterpreterState_Main();
    if (interp != nullptr) {
      PyThreadState *main_thread = nullptr;
      for (PyThreadState *thread_state = PyInterpreterState_ThreadHead(interp);
           thread_state != nullptr;
           thread_state = PyThreadState_Next(thread_state)) {
        if (main_thread == nullptr || main_thread->id > thread_state->id) {
          main_thread = thread_state;
        }
      }

      if (main_thread != nullptr && main_thread != current &&
          get_location_from_thread(main_thread, filename, lineno)) {
        found = true;
        other_thread = true;
      }

      if (!found) {
        for (PyThreadState *thread_state = PyInterpreterState_ThreadHead(interp);
             thread_state != nullptr;
             thread_state = PyThreadState_Next(thread_state)) {
          if (thread_state == current || thread_state == main_thread) {
            continue;
          }
          if (get_location_from_thread(thread_state, filename, lineno)) {
            found = true;
            other_thread = true;
            break;
          }
        }
      }
    }
  }

  PyGILState_Release(gil);
  return found;
}

static SourceLine current_python_line() {
  while (!g_source_contexts.empty() &&
         !g_source_contexts.back().session->load()) {
    g_source_contexts.pop_back();
  }
  if (!g_source_contexts.empty()) {
    return g_source_contexts.back().line;
  }
  SourceLine line{"<unknown>", 0};
  bool other_thread = false;
  if (!get_python_location(line.filename, line.lineno, other_thread)) {
    line.filename = "<unknown>";
    line.lineno = 0;
    line.attribution = "unknown";
  } else if (other_thread) {
    line.attribution = "other_thread_heuristic";
  }
  return line;
}

static void store_launch_attribution(uint32_t correlation_id,
                                     SourceLine line) {
  if (correlation_id == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_correlation_mutex);
  g_correlation_map[correlation_id] = std::move(line);
}

static void record_sync_event(SourceLine line) {
  std::lock_guard<std::mutex> lock(g_sync_mutex);
  g_sync_events.push_back(std::move(line));
}

// correlationData is shared storage between the ENTER and EXIT callbacks for
// one API invocation. Stash the Python line at ENTER (while the caller still
// has a stack) and read it back at EXIT when correlationId is valid.
static void stash_line_for_callback(const CUpti_CallbackData *cb_info,
                                    SourceLine line) {
  if (cb_info == nullptr || cb_info->correlationData == nullptr) {
    return;
  }
  *cb_info->correlationData = reinterpret_cast<uint64_t>(
      new SourceLine(std::move(line)));
}

static SourceLine take_stashed_line(const CUpti_CallbackData *cb_info) {
  if (cb_info == nullptr || cb_info->correlationData == nullptr ||
      *cb_info->correlationData == 0) {
    return current_python_line();
  }
  SourceLine *stored =
      reinterpret_cast<SourceLine *>(*cb_info->correlationData);
  SourceLine line = *stored;
  delete stored;
  *cb_info->correlationData = 0;
  return line;
}

static bool is_kernel_launch_callback(const char *function_name) {
  return function_name != nullptr &&
         std::strstr(function_name, "LaunchKernel") != nullptr;
}

static bool is_device_sync_callback(const char *function_name) {
  if (function_name == nullptr) {
    return false;
  }
  return std::strcmp(function_name, "cudaDeviceSynchronize") == 0 ||
         std::strcmp(function_name, "cuCtxSynchronize") == 0 ||
         std::strcmp(function_name, "cudaStreamSynchronize") == 0;
}

// ---------------------------------------------------------------------------
// CUPTI Activity API — kernel completion records
// ---------------------------------------------------------------------------

static void attach_pm_counters(CompletedKernel &kernel) {
  if (kernel.start_ns >= kernel.end_ns) {
    return;
  }
  if (scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE) {
    scalene_cupti_range::attach_counters(kernel.filename, kernel.lineno,
                                         kernel.start_ns, kernel.counters);
    return;
  }
  if (!scalene_cupti_pm::is_active() && !scalene_cupti_pm::has_pm_samples()) {
    return;
  }
  scalene_cupti_pm::note_activity_timestamp(kernel.start_ns);
  scalene_cupti_pm::note_activity_timestamp(kernel.end_ns);
  std::unordered_map<std::string, double> window;
  scalene_cupti_pm::counters_for_window(kernel.start_ns, kernel.end_ns, window);
  for (const auto &entry : window) {
    if (entry.second > 0.0) {
      kernel.counters[entry.first] = entry.second;
    }
  }
}

static void attach_pm_counters_to_pending() {
  if (scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE) {
    if (scalene_cupti_range::is_active()) {
      scalene_cupti_range::on_sync(pm_device_index());
    }
    scalene_cupti_range::begin_attach_batch();
    std::lock_guard<std::mutex> lock(g_completed_mutex);
    for (CompletedKernel &kernel : g_completed_kernels) {
      if (!kernel.counters.empty()) {
        continue;
      }
      attach_pm_counters(kernel);
    }
    scalene_cupti_range::end_attach_batch();
    return;
  }
  if (!scalene_cupti_pm::is_active() && !scalene_cupti_pm::has_pm_samples()) {
    return;
  }
  if (scalene_cupti_pm::is_active()) {
    scalene_cupti_pm::flush();
  }
  std::lock_guard<std::mutex> lock(g_completed_mutex);
  if (g_completed_kernels.empty()) {
    return;
  }
  for (CompletedKernel &kernel : g_completed_kernels) {
    // Multi-pass: merge metrics from each PM pass; do not clear prior slots.
    scalene_cupti_pm::prepare_calibration_anchor(kernel.start_ns);
    attach_pm_counters(kernel);
  }
}

static void handle_kernel_activity(CUpti_Activity *record) {
  CUpti_ActivityKernel4 *kernel = reinterpret_cast<CUpti_ActivityKernel4 *>(record);
  if (kernel->end <= kernel->start) {
    return;
  }
  g_activity_records.fetch_add(1);

  SourceLine line{"<unknown>", 0, "unknown"};
  {
    std::lock_guard<std::mutex> lock(g_correlation_mutex);
    auto it = g_correlation_map.find(kernel->correlationId);
    if (it != g_correlation_map.end()) {
      line = it->second;
      g_correlation_map.erase(it);
    } else {
      g_unmatched_records.fetch_add(1);
    }
  }

  CompletedKernel completed;
  completed.filename = std::move(line.filename);
  completed.lineno = line.lineno;
  completed.attribution = std::move(line.attribution);
  completed.device_id = static_cast<int>(kernel->deviceId);
  g_tracked_pm_device.store(completed.device_id);
  completed.start_ns = kernel->start;
  completed.end_ns = kernel->end;
  completed.duration_ns = kernel->end - kernel->start;
  if (kernel->name != nullptr && kernel->name[0] != '\0') {
    completed.name = kernel->name;
  }
  completed.grid_x = kernel->gridX;
  completed.grid_y = kernel->gridY;
  completed.grid_z = kernel->gridZ;
  completed.block_x = kernel->blockX;
  completed.block_y = kernel->blockY;
  completed.block_z = kernel->blockZ;

  if (scalene_cupti_pm::is_active()) {
    scalene_cupti_pm::note_activity_timestamp(kernel->start);
    scalene_cupti_pm::note_activity_timestamp(kernel->end);
    scalene_cupti_pm::prepare_calibration_anchor(kernel->start);
  }

  std::lock_guard<std::mutex> lock(g_completed_mutex);
  g_completed_kernels.push_back(std::move(completed));
}

static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size,
                                      size_t *max_num_records) {
  std::unique_ptr<uint8_t[]> owned;
  {
    std::lock_guard<std::mutex> lock(g_buffer_mutex);
    if (!g_free_activity_buffers.empty()) {
      owned = std::move(g_free_activity_buffers.back());
      g_free_activity_buffers.pop_back();
    }
  }
  if (!owned) {
    owned.reset(new (std::nothrow) uint8_t[kActivityBufferBytes]);
  }
  *buffer = owned.release();
  *size = *buffer == nullptr ? 0 : kActivityBufferBytes;
  *max_num_records = 0;
}

static void recycle_activity_buffer(uint8_t *buffer) {
  std::unique_ptr<uint8_t[]> owned(buffer);
  std::lock_guard<std::mutex> lock(g_buffer_mutex);
  if (owned && g_free_activity_buffers.size() < 8) {
    g_free_activity_buffers.push_back(std::move(owned));
  }
}

static void CUPTIAPI buffer_completed(CUcontext /*ctx*/, uint32_t /*stream_id*/,
                                      uint8_t *buffer, size_t /*size*/,
                                      size_t valid_size) {
  // CUPTI owns each buffer until this callback. Never hand an in-flight buffer
  // to another requesting host thread (CUDA 13 uses per-thread buffers).
  std::unique_ptr<uint8_t[], decltype(&recycle_activity_buffer)> owned(
      buffer, recycle_activity_buffer);
  size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS) {
    g_dropped_records.fetch_add(dropped);
  }
  if (valid_size == 0) {
    return;
  }

  CUpti_Activity *record = nullptr;
  CUptiResult status =
      cuptiActivityGetNextRecord(buffer, valid_size, &record);
  while (status == CUPTI_SUCCESS) {
    if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL ||
        record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      handle_kernel_activity(record);
    }
    status = cuptiActivityGetNextRecord(buffer, valid_size, &record);
  }
}

// ---------------------------------------------------------------------------
// CUPTI Callback API — kernel launch and sync interception
// ---------------------------------------------------------------------------

static void CUPTIAPI api_callback(void * /*userdata*/,
                                  CUpti_CallbackDomain domain,
                                  CUpti_CallbackId /*cbid*/,
                                  const CUpti_CallbackData *cb_info) {
  if (!g_profiling.load(std::memory_order_relaxed)) {
    return;
  }
  if (cb_info == nullptr) {
    return;
  }
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API &&
      domain != CUPTI_CB_DOMAIN_DRIVER_API) {
    return;
  }

  const char *name = cb_info->functionName;
  const bool is_launch = is_kernel_launch_callback(name);
  const bool is_sync = is_device_sync_callback(name);
  if (!is_launch && !is_sync) {
    return;
  }

  if (cb_info->callbackSite == CUPTI_API_ENTER) {
    SourceLine launch_line = current_python_line();
    if (is_launch && g_pm_enabled.load()) {
      const bool range_mode =
          scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE;
      if (range_mode &&
          scalene_cupti_range::line_is_targeted(launch_line.filename,
                                                launch_line.lineno)) {
        scalene_cupti_range::note_pending_kernel(launch_line.filename,
                                                 launch_line.lineno);
        scalene_cupti_range::on_target_launch(pm_device_index());
      } else if (!range_mode && !scalene_cupti_pm::is_active() &&
                 !scalene_cupti_pm::start_failed()) {
        const bool multipass =
            scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::MULTIPASS;
        if (!multipass || !scalene_cupti_pm::multipass_session_active()) {
          scalene_cupti_pm::start(pm_device_index());
        }
      }
    }
    stash_line_for_callback(cb_info, std::move(launch_line));
    return;
  }
  if (cb_info->callbackSite != CUPTI_API_EXIT) {
    return;
  }

  SourceLine line = take_stashed_line(cb_info);
  if (is_launch) {
    store_launch_attribution(cb_info->correlationId, std::move(line));
  } else {
    record_sync_event(std::move(line));
    // Sync returns after pending kernels finish; flush Activity, attach PM to
    // completed kernels, then rotate so each archived pass has activity bounds
    // and a calibrated timestamp offset (Windows relies on this path).
    if (g_initialized.load()) {
      scalene_cupti_pm::flush();
      cuptiActivityFlushAll(0);
      attach_pm_counters_to_pending();
      if (scalene_cupti_pm::pm_mode() != scalene_cupti_pm::PmMode::RANGE) {
        scalene_cupti_pm::maybe_rotate_multipass(pm_device_index());
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Session lifecycle
// ---------------------------------------------------------------------------

static bool check_cupti(CUptiResult result, const char *context) {
  if (result == CUPTI_SUCCESS) {
    return true;
  }
  const char *err = nullptr;
  cuptiGetResultString(result, &err);
  if (err != nullptr) {
    PyErr_Format(PyExc_RuntimeError, "CUPTI error in %s: %s", context, err);
  } else {
    PyErr_Format(PyExc_RuntimeError, "CUPTI error in %s", context);
  }
  return false;
}

static PyObject *cupti_start(PyObject * /*self*/, PyObject * /*args*/) {
  if (g_profiling.load()) {
    Py_RETURN_NONE;
  }

  g_activity_records.store(0);
  g_unmatched_records.store(0);
  g_dropped_records.store(0);

  CUptiResult status = cuptiActivityRegisterCallbacks(buffer_requested,
                                                      buffer_completed);
  if (!check_cupti(status, "cuptiActivityRegisterCallbacks")) {
    return nullptr;
  }

  status = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  if (!check_cupti(status, "cuptiActivityEnable")) {
    return nullptr;
  }

  status = cuptiSubscribe(&g_subscriber,
                          reinterpret_cast<CUpti_CallbackFunc>(api_callback),
                          nullptr);
  if (!check_cupti(status, "cuptiSubscribe")) {
    return nullptr;
  }

  status = cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
  if (!check_cupti(status, "cuptiEnableDomain RUNTIME")) {
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
    return nullptr;
  }

  status = cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
  if (!check_cupti(status, "cuptiEnableDomain DRIVER")) {
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
    return nullptr;
  }

  g_profiling.store(true);
  g_initialized.store(true);

  Py_RETURN_NONE;
}

static PyObject *cupti_stop(PyObject * /*self*/, PyObject * /*args*/) {
  if (!g_profiling.load()) {
    Py_RETURN_NONE;
  }

  // Collect PM samples and pending Activity records while callbacks are still
  // active. Programs that enqueue many async kernels and synchronize once
  // rely on this final flush (see test/cupti_smoke.py).
  scalene_cupti_pm::flush();
  cuptiActivityFlushAll(0);
  attach_pm_counters_to_pending();

  g_profiling.store(false);

  if (g_subscriber != nullptr) {
    cuptiActivityFlushAll(0);
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
  }

  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  if (scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE) {
    scalene_cupti_range::stop();
  } else {
    scalene_cupti_pm::stop();
  }

  {
    std::lock_guard<std::mutex> lock(g_correlation_mutex);
    g_correlation_map.clear();
  }

  Py_RETURN_NONE;
}

static PyObject *cupti_flush(PyObject * /*self*/, PyObject * /*args*/) {
  if (!g_initialized.load()) {
    Py_RETURN_NONE;
  }
  // PM decode before Activity flush: kernels processed here get counters at drain.
  scalene_cupti_pm::flush();
  cuptiActivityFlushAll(0);
  Py_RETURN_NONE;
}

static PyObject *make_counter_dict(
    const std::unordered_map<std::string, double> &counters) {
  PyObject *counter_dict = PyDict_New();
  if (counter_dict == nullptr) {
    return nullptr;
  }
  for (const auto &entry : counters) {
    PyObject *value = PyFloat_FromDouble(entry.second);
    if (value == nullptr ||
        PyDict_SetItemString(counter_dict, entry.first.c_str(), value) < 0) {
      Py_XDECREF(value);
      Py_DECREF(counter_dict);
      return nullptr;
    }
    Py_DECREF(value);
  }
  return counter_dict;
}

static PyObject *make_kernel_meta_dict(const CompletedKernel &kernel) {
  PyObject *meta = PyDict_New();
  if (meta == nullptr) {
    return nullptr;
  }
  PyObject *source = PyUnicode_FromString(kernel.attribution.c_str());
  if (source == nullptr ||
      PyDict_SetItemString(meta, "attribution_source", source) < 0) {
    Py_XDECREF(source);
    Py_DECREF(meta);
    return nullptr;
  }
  Py_DECREF(source);
  if (!kernel.name.empty()) {
    if (PyDict_SetItemString(meta, "name", PyUnicode_FromString(kernel.name.c_str())) <
        0) {
      Py_DECREF(meta);
      return nullptr;
    }
  }
  PyObject *grid = Py_BuildValue("(iii)", static_cast<int>(kernel.grid_x),
                                 static_cast<int>(kernel.grid_y),
                                 static_cast<int>(kernel.grid_z));
  PyObject *block = Py_BuildValue("(iii)", static_cast<int>(kernel.block_x),
                                  static_cast<int>(kernel.block_y),
                                  static_cast<int>(kernel.block_z));
  if (grid == nullptr || block == nullptr) {
    Py_XDECREF(grid);
    Py_XDECREF(block);
    Py_DECREF(meta);
    return nullptr;
  }
  if (PyDict_SetItemString(meta, "grid", grid) < 0 ||
      PyDict_SetItemString(meta, "block", block) < 0) {
    Py_DECREF(grid);
    Py_DECREF(block);
    Py_DECREF(meta);
    return nullptr;
  }
  Py_DECREF(grid);
  Py_DECREF(block);
  return meta;
}

static PyObject *make_kernel_tuple(const CompletedKernel &kernel) {
  PyObject *counter_dict = make_counter_dict(kernel.counters);
  if (counter_dict == nullptr) {
    return nullptr;
  }
  PyObject *meta = make_kernel_meta_dict(kernel);
  if (meta == nullptr) {
    Py_DECREF(counter_dict);
    return nullptr;
  }
  PyObject *tuple = Py_BuildValue(
      "(s,i,i,KKKOO)", kernel.filename.c_str(), kernel.lineno, kernel.device_id,
      static_cast<unsigned long long>(kernel.duration_ns),
      static_cast<unsigned long long>(kernel.start_ns),
      static_cast<unsigned long long>(kernel.end_ns), counter_dict, meta);
  Py_DECREF(counter_dict);
  Py_DECREF(meta);
  return tuple;
}

static PyObject *cupti_query_pm_window(PyObject * /*self*/, PyObject *args) {
  unsigned long long start_ns = 0;
  unsigned long long end_ns = 0;
  if (!PyArg_ParseTuple(args, "KK", &start_ns, &end_ns)) {
    return nullptr;
  }
  if (start_ns >= end_ns) {
    return PyDict_New();
  }
  if (scalene_cupti_pm::is_active()) {
    scalene_cupti_pm::flush();
  } else if (!scalene_cupti_pm::has_pm_samples()) {
    return PyDict_New();
  }
  std::unordered_map<std::string, double> counters;
  scalene_cupti_pm::prepare_calibration_anchor(start_ns);
  scalene_cupti_pm::counters_for_window(start_ns, end_ns, counters);
  return make_counter_dict(counters);
}

static bool hold_kernel_pending_counters(const CompletedKernel &kernel) {
  if (scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE) {
    return scalene_cupti_range::line_is_targeted(kernel.filename, kernel.lineno);
  }
  return true;
}

static PyObject *cupti_drain(PyObject * /*self*/, PyObject *args) {
  int force = 0;
  if (!PyArg_ParseTuple(args, "|p", &force)) {
    return nullptr;
  }

  attach_pm_counters_to_pending();

  std::vector<CompletedKernel> local;
  {
    std::lock_guard<std::mutex> lock(g_completed_mutex);
    // While profiling, PM samples arrive asynchronously after a kernel
    // finishes. Draining kernels before counters attach would record them
    // without PM data forever (see test/cupti_pm_diag.py vs cupti_bench.py).
    const bool hold_empty =
        !force && g_profiling.load() &&
        !(scalene_cupti_pm::pm_mode() == scalene_cupti_pm::PmMode::RANGE
              ? scalene_cupti_range::start_failed()
              : scalene_cupti_pm::start_failed());
    if (!hold_empty) {
      local.swap(g_completed_kernels);
    } else {
      std::vector<CompletedKernel> remaining;
      remaining.reserve(g_completed_kernels.size());
      for (CompletedKernel &kernel : g_completed_kernels) {
        if (kernel.counters.empty() && hold_kernel_pending_counters(kernel)) {
          remaining.push_back(std::move(kernel));
        } else {
          local.push_back(std::move(kernel));
        }
      }
      g_completed_kernels = std::move(remaining);
    }
  }

  PyObject *result = PyList_New(static_cast<Py_ssize_t>(local.size()));
  if (result == nullptr) {
    return nullptr;
  }

  for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(local.size()); ++i) {
    PyObject *tuple = make_kernel_tuple(local[static_cast<size_t>(i)]);
    if (tuple == nullptr) {
      Py_DECREF(result);
      return nullptr;
    }
    PyList_SET_ITEM(result, i, tuple);
  }
  return result;
}

static PyObject *cupti_drain_sync_events(PyObject * /*self*/, PyObject * /*args*/) {
  std::vector<SourceLine> local;
  {
    std::lock_guard<std::mutex> lock(g_sync_mutex);
    local.swap(g_sync_events);
  }

  PyObject *result = PyList_New(static_cast<Py_ssize_t>(local.size()));
  if (result == nullptr) {
    return nullptr;
  }

  for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(local.size()); ++i) {
    const SourceLine &line = local[static_cast<size_t>(i)];
    PyObject *tuple = Py_BuildValue("(s,i)", line.filename.c_str(), line.lineno);
    if (tuple == nullptr) {
      Py_DECREF(result);
      return nullptr;
    }
    PyList_SET_ITEM(result, i, tuple);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Module entry points
// ---------------------------------------------------------------------------

static PyObject *cupti_version(PyObject * /*self*/, PyObject * /*args*/) {
  uint32_t version = 0;
  if (cuptiGetVersion(&version) != CUPTI_SUCCESS) {
    return PyLong_FromLong(0);
  }
  return PyLong_FromUnsignedLong(version);
}

static PyObject *cupti_is_available(PyObject * /*self*/, PyObject * /*args*/) {
  Py_RETURN_TRUE;
}

static PyObject *cupti_set_pm_enabled(PyObject * /*self*/, PyObject *args) {
  int enabled = 0;
  if (!PyArg_ParseTuple(args, "p", &enabled)) {
    return nullptr;
  }
  g_pm_enabled.store(enabled != 0);
  Py_RETURN_NONE;
}

static PyObject *cupti_set_pm_mode(PyObject * /*self*/, PyObject *args) {
  int mode = 0;
  if (!PyArg_ParseTuple(args, "i", &mode)) {
    return nullptr;
  }
  scalene_cupti_pm::PmMode pm_mode = scalene_cupti_pm::PmMode::SAMPLED;
  if (mode == 1) {
    pm_mode = scalene_cupti_pm::PmMode::MULTIPASS;
  } else if (mode == 2) {
    pm_mode = scalene_cupti_pm::PmMode::RANGE;
  }
  scalene_cupti_pm::set_pm_mode(pm_mode);
  Py_RETURN_NONE;
}

static PyObject *cupti_set_range_targets(PyObject * /*self*/, PyObject *args) {
  PyObject *seq = nullptr;
  if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &seq)) {
    return nullptr;
  }
  std::vector<std::pair<std::string, int>> targets;
  const Py_ssize_t n = PyList_GET_SIZE(seq);
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject *item = PyList_GET_ITEM(seq, i);
    if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 2) {
      continue;
    }
    PyObject *path_obj = PyTuple_GET_ITEM(item, 0);
    PyObject *line_obj = PyTuple_GET_ITEM(item, 1);
    if (!PyUnicode_Check(path_obj) || !PyLong_Check(line_obj)) {
      continue;
    }
    Py_ssize_t len = 0;
    const char *path = PyUnicode_AsUTF8AndSize(path_obj, &len);
    if (path == nullptr) {
      continue;
    }
    targets.emplace_back(std::string(path, static_cast<size_t>(len)),
                         static_cast<int>(PyLong_AsLong(line_obj)));
  }
  scalene_cupti_range::set_targets(targets);
  Py_RETURN_NONE;
}

static PyObject *cupti_set_preferred_pm_slot(PyObject * /*self*/, PyObject *args) {
  int slot = -1;
  if (!PyArg_ParseTuple(args, "i", &slot)) {
    return nullptr;
  }
  scalene_cupti_pm::set_preferred_slot(slot);
  Py_RETURN_NONE;
}

static PyObject *cupti_maybe_rotate_pm_pass(PyObject * /*self*/, PyObject *args) {
  int device = -1;
  if (!PyArg_ParseTuple(args, "|i", &device)) {
    return nullptr;
  }
  if (device < 0) {
    device = pm_device_index();
  }
  scalene_cupti_pm::maybe_rotate_multipass(device);
  Py_RETURN_NONE;
}

static PyObject *cupti_primary_device(PyObject * /*self*/, PyObject * /*args*/) {
  return PyLong_FromLong(pm_device_index());
}

static PyObject *cupti_finalize_multipass(PyObject * /*self*/, PyObject * /*args*/) {
  scalene_cupti_pm::finalize_multipass();
  Py_RETURN_NONE;
}

static PyObject *cupti_drain_range_merged(PyObject * /*self*/, PyObject * /*args*/) {
  if (scalene_cupti_pm::pm_mode() != scalene_cupti_pm::PmMode::RANGE) {
    return PyList_New(0);
  }
  const std::vector<scalene_cupti_range::RangeLineCounters> rows =
      scalene_cupti_range::export_merged_line_counters();
  PyObject *list = PyList_New(static_cast<Py_ssize_t>(rows.size()));
  if (list == nullptr) {
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(rows.size()); ++i) {
    const scalene_cupti_range::RangeLineCounters &row = rows[static_cast<size_t>(i)];
    PyObject *counter_dict = PyDict_New();
    if (counter_dict == nullptr) {
      Py_DECREF(list);
      return nullptr;
    }
    for (const auto &entry : row.counters) {
      PyObject *key = PyUnicode_FromString(entry.first.c_str());
      PyObject *val = PyFloat_FromDouble(entry.second);
      if (key == nullptr || val == nullptr) {
        Py_XDECREF(key);
        Py_XDECREF(val);
        Py_DECREF(counter_dict);
        Py_DECREF(list);
        return nullptr;
      }
      if (PyDict_SetItem(counter_dict, key, val) != 0) {
        Py_DECREF(key);
        Py_DECREF(val);
        Py_DECREF(counter_dict);
        Py_DECREF(list);
        return nullptr;
      }
      Py_DECREF(key);
      Py_DECREF(val);
    }
    PyObject *meta = PyDict_New();
    if (meta == nullptr) {
      Py_DECREF(counter_dict);
      Py_DECREF(list);
      return nullptr;
    }
    PyObject *bytes_replay = PyLong_FromSize_t(row.bytes_replay_count);
    PyObject *inst_replay = PyLong_FromSize_t(row.inst_replay_count);
    if (bytes_replay == nullptr || inst_replay == nullptr ||
        PyDict_SetItemString(meta, "bytes_replay_count", bytes_replay) < 0 ||
        PyDict_SetItemString(meta, "inst_replay_count", inst_replay) < 0) {
      Py_XDECREF(bytes_replay);
      Py_XDECREF(inst_replay);
      Py_DECREF(meta);
      Py_DECREF(counter_dict);
      Py_DECREF(list);
      return nullptr;
    }
    Py_DECREF(bytes_replay);
    Py_DECREF(inst_replay);
    PyObject *tuple = Py_BuildValue("siOO", row.filename.c_str(), row.lineno,
                                    counter_dict, meta);
    Py_DECREF(counter_dict);
    Py_DECREF(meta);
    if (tuple == nullptr) {
      Py_DECREF(list);
      return nullptr;
    }
    PyList_SET_ITEM(list, i, tuple);
  }
  return list;
}

static void destroy_source_session(PyObject *capsule) {
  auto *session = static_cast<SourceSession *>(
      PyCapsule_GetPointer(capsule, kSourceSession));
  if (session != nullptr) {
    (*session)->store(false);
    delete session;
  }
}

static PyObject *new_source_session(PyObject *, PyObject *) {
  auto *session = new SourceSession(std::make_shared<std::atomic<bool>>(true));
  PyObject *capsule = PyCapsule_New(session, kSourceSession, destroy_source_session);
  if (capsule == nullptr) {
    delete session;
  }
  return capsule;
}

static PyObject *end_source_session(PyObject *, PyObject *capsule) {
  auto *session = static_cast<SourceSession *>(
      PyCapsule_GetPointer(capsule, kSourceSession));
  if (session == nullptr) {
    return nullptr;
  }
  (*session)->store(false);
  Py_RETURN_NONE;
}

static PyObject *push_source_context(PyObject *, PyObject *args) {
  PyObject *capsule;
  const char *filename;
  const char *source;
  int lineno;
  if (!PyArg_ParseTuple(args, "Osis", &capsule, &filename, &lineno, &source)) {
    return nullptr;
  }
  auto *session = static_cast<SourceSession *>(
      PyCapsule_GetPointer(capsule, kSourceSession));
  if (session == nullptr) {
    return nullptr;
  }
  if (!(*session)->load() || lineno <= 0) {
    PyErr_SetString(PyExc_ValueError, "Inactive source session or invalid line");
    return nullptr;
  }
  while (!g_source_contexts.empty() &&
         !g_source_contexts.back().session->load()) {
    g_source_contexts.pop_back();
  }
  const size_t token = g_source_contexts.size();
  g_source_contexts.push_back(
      {SourceLine{filename, lineno, source}, *session});
  return PyLong_FromSize_t(token);
}

static PyObject *pop_source_context(PyObject *, PyObject *args) {
  Py_ssize_t token;
  if (!PyArg_ParseTuple(args, "n", &token)) {
    return nullptr;
  }
  if (token < 0 || static_cast<size_t>(token) >= g_source_contexts.size()) {
    PyErr_SetString(PyExc_ValueError, "Source context token is not active on this thread");
    return nullptr;
  }
  g_source_contexts.resize(static_cast<size_t>(token));
  Py_RETURN_NONE;
}

static PyObject *collection_diagnostics(PyObject *, PyObject *) {
  return Py_BuildValue(
      "{sK,sK,sK}", "kernel_records",
      static_cast<unsigned long long>(g_activity_records.load()),
      "unmatched_correlation_records",
      static_cast<unsigned long long>(g_unmatched_records.load()),
      "dropped_activity_records",
      static_cast<unsigned long long>(g_dropped_records.load()));
}

static PyMethodDef ScaleneCuptiMethods[] = {
    {"collection_diagnostics", collection_diagnostics, METH_NOARGS,
     "Return collected, unmatched-correlation, and CUPTI-dropped record counts."},
    {"new_source_session", new_source_session, METH_NOARGS,
     "Create a cancellable explicit source-attribution session."},
    {"end_source_session", end_source_session, METH_O,
     "Invalidate the session on every thread, including failed backward nodes."},
    {"push_source_context", push_source_context, METH_VARARGS,
     "Push (session, filename, line, provenance) on the calling thread."},
    {"pop_source_context", pop_source_context, METH_VARARGS,
     "Restore the calling thread's source stack to the returned token."},
    {"version", cupti_version, METH_NOARGS,
     "Return the linked CUPTI version (0 on failure)."},
    {"is_available", cupti_is_available, METH_NOARGS,
     "Return True if the CUPTI backend compiled and linked successfully."},
    {"set_pm_enabled", cupti_set_pm_enabled, METH_VARARGS,
     "Enable or disable lazy PM Sampling startup (Activity API unaffected)."},
    {"set_pm_mode", cupti_set_pm_mode, METH_VARARGS,
     "Set PM mode: 0=sampled, 1=multipass, 2=range (precise)."},
    {"set_range_targets", cupti_set_range_targets, METH_VARARGS,
     "Set [(filename, lineno), ...] for range profiling."},
    {"set_preferred_pm_slot", cupti_set_preferred_pm_slot, METH_VARARGS,
     "Prefer a single metric slot index for sampled mode (-1=auto)."},
    {"maybe_rotate_pm_pass", cupti_maybe_rotate_pm_pass, METH_VARARGS,
     "Rotate multi-pass PM if the interval elapsed."},
    {"primary_device", cupti_primary_device, METH_NOARGS,
     "Return CUDA device index from recent kernel activity (default 0)."},
    {"finalize_multipass", cupti_finalize_multipass, METH_NOARGS,
     "Archive the final multi-pass PM samples before profile stop."},
    {"drain_range_merged", cupti_drain_range_merged, METH_NOARGS,
     "Return [(filename, lineno, counters_dict), ...] for range mode targets."},
    {"start", cupti_start, METH_NOARGS,
     "Subscribe to CUPTI callbacks and enable kernel activity collection."},
    {"stop", cupti_stop, METH_NOARGS,
     "Stop CUPTI profiling and release subscriptions."},
    {"flush", cupti_flush, METH_NOARGS,
     "Flush pending CUPTI activity records into the completion buffer."},
    {"drain", cupti_drain, METH_VARARGS,
     "Return and clear completed kernel records as Python tuples. "
     "Optional force=True drains all pending kernels (used at profile stop)."},
    {"drain_sync_events", cupti_drain_sync_events, METH_NOARGS,
     "Return and clear cudaDeviceSynchronize attribution records."},
    {"query_pm_window", cupti_query_pm_window, METH_VARARGS,
     "Return PM counter dict for an Activity timestamp window [start_ns, end_ns]."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef scalene_cupti_backend_module = {
    PyModuleDef_HEAD_INIT,
    "scalene_cupti_backend",
    "CUPTI-based GPU profiler backend for Scalene.",
    -1,
    ScaleneCuptiMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit_scalene_cupti_backend(void) {
  return PyModule_Create(&scalene_cupti_backend_module);
}
