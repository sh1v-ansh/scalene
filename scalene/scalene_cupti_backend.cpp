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

#include <frameobject.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr size_t kActivityBufferBytes = 1024 * 1024;

struct SourceLine {
  std::string filename;
  int lineno;
};

struct CompletedKernel {
  std::string filename;
  int lineno;
  int device_id;
  uint64_t start_ns;
  uint64_t end_ns;
  uint64_t duration_ns;
  std::unordered_map<std::string, double> counters;
};

std::atomic<bool> g_profiling{false};
std::atomic<bool> g_initialized{false};

CUpti_SubscriberHandle g_subscriber = nullptr;
uint8_t *g_activity_buffer = nullptr;

std::mutex g_correlation_mutex;
std::unordered_map<uint32_t, SourceLine> g_correlation_map;

std::mutex g_completed_mutex;
std::vector<CompletedKernel> g_completed_kernels;

std::mutex g_sync_mutex;
std::vector<SourceLine> g_sync_events;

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

static bool get_python_location(std::string &filename, int &lineno) {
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
  SourceLine line{"<unknown>", 0};
  if (!get_python_location(line.filename, line.lineno)) {
    line.filename = "<unknown>";
    line.lineno = 0;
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
  if (!scalene_cupti_pm::is_active() || kernel.start_ns >= kernel.end_ns) {
    return;
  }
  scalene_cupti_pm::counters_for_window(kernel.start_ns, kernel.end_ns,
                                        kernel.counters);
}

static void attach_pm_counters_to_pending() {
  if (!scalene_cupti_pm::is_active()) {
    return;
  }
  scalene_cupti_pm::flush();
  std::lock_guard<std::mutex> lock(g_completed_mutex);
  for (CompletedKernel &kernel : g_completed_kernels) {
    kernel.counters.clear();
    attach_pm_counters(kernel);
  }
}

static void handle_kernel_activity(CUpti_Activity *record) {
  CUpti_ActivityKernel4 *kernel = reinterpret_cast<CUpti_ActivityKernel4 *>(record);
  if (kernel->end <= kernel->start) {
    return;
  }

  SourceLine line{"<unknown>", 0};
  {
    std::lock_guard<std::mutex> lock(g_correlation_mutex);
    auto it = g_correlation_map.find(kernel->correlationId);
    if (it != g_correlation_map.end()) {
      line = it->second;
      g_correlation_map.erase(it);
    }
  }

  CompletedKernel completed;
  completed.filename = std::move(line.filename);
  completed.lineno = line.lineno;
  completed.device_id = static_cast<int>(kernel->deviceId);
  completed.start_ns = kernel->start;
  completed.end_ns = kernel->end;
  completed.duration_ns = kernel->end - kernel->start;

  std::lock_guard<std::mutex> lock(g_completed_mutex);
  g_completed_kernels.push_back(std::move(completed));
}

static void CUPTIAPI buffer_requested(uint8_t **buffer, size_t *size,
                                      size_t *max_num_records) {
  *buffer = g_activity_buffer;
  *size = kActivityBufferBytes;
  *max_num_records = 0;
}

static void CUPTIAPI buffer_completed(CUcontext /*ctx*/, uint32_t /*stream_id*/,
                                      uint8_t *buffer, size_t /*size*/,
                                      size_t valid_size) {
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
    if (is_launch && !scalene_cupti_pm::is_active()) {
      static std::atomic<bool> pm_start_attempted{false};
      if (!pm_start_attempted.exchange(true)) {
        scalene_cupti_pm::start(0);
      }
    }
    stash_line_for_callback(cb_info, current_python_line());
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
    // Sync returns after pending kernels finish; flush PM then Activity so drain
    // can attach counters to kernels still in the completion queue.
    if (g_initialized.load()) {
      scalene_cupti_pm::flush();
      cuptiActivityFlushAll(0);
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

  if (g_activity_buffer == nullptr) {
    g_activity_buffer = new uint8_t[kActivityBufferBytes];
  }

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

  g_profiling.store(false);

  if (g_subscriber != nullptr) {
    cuptiActivityFlushAll(0);
    cuptiUnsubscribe(g_subscriber);
    g_subscriber = nullptr;
  }

  cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  attach_pm_counters_to_pending();
  scalene_cupti_pm::stop();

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

static PyObject *make_kernel_tuple(const CompletedKernel &kernel) {
  if (kernel.counters.empty()) {
    return Py_BuildValue("(s,i,i,K)", kernel.filename.c_str(), kernel.lineno,
                         kernel.device_id,
                         static_cast<unsigned long long>(kernel.duration_ns));
  }

  PyObject *counter_dict = PyDict_New();
  if (counter_dict == nullptr) {
    return nullptr;
  }
  for (const auto &entry : kernel.counters) {
    PyObject *value = PyFloat_FromDouble(entry.second);
    if (value == nullptr ||
        PyDict_SetItemString(counter_dict, entry.first.c_str(), value) < 0) {
      Py_XDECREF(value);
      Py_DECREF(counter_dict);
      return nullptr;
    }
    Py_DECREF(value);
  }

  PyObject *tuple = Py_BuildValue(
      "(s,i,i,KO)", kernel.filename.c_str(), kernel.lineno, kernel.device_id,
      static_cast<unsigned long long>(kernel.duration_ns), counter_dict);
  Py_DECREF(counter_dict);
  return tuple;
}

static PyObject *cupti_drain(PyObject * /*self*/, PyObject * /*args*/) {
  attach_pm_counters_to_pending();

  std::vector<CompletedKernel> local;
  {
    std::lock_guard<std::mutex> lock(g_completed_mutex);
    local.swap(g_completed_kernels);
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

static PyMethodDef ScaleneCuptiMethods[] = {
    {"version", cupti_version, METH_NOARGS,
     "Return the linked CUPTI version (0 on failure)."},
    {"is_available", cupti_is_available, METH_NOARGS,
     "Return True if the CUPTI backend compiled and linked successfully."},
    {"start", cupti_start, METH_NOARGS,
     "Subscribe to CUPTI callbacks and enable kernel activity collection."},
    {"stop", cupti_stop, METH_NOARGS,
     "Stop CUPTI profiling and release subscriptions."},
    {"flush", cupti_flush, METH_NOARGS,
     "Flush pending CUPTI activity records into the completion buffer."},
    {"drain", cupti_drain, METH_NOARGS,
     "Return and clear completed kernel records as Python tuples."},
    {"drain_sync_events", cupti_drain_sync_events, METH_NOARGS,
     "Return and clear cudaDeviceSynchronize attribution records."},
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
