"""PoC #2 — production-shaped multi-GPU attribution: automatic correlation-id
stamping via TorchDispatchMode, read back by a MOCK CUPTI callback (by id, not
by stack-walk).

This models the real fix end to end:
  1. A TorchDispatchMode intercepts every aten op, assigns a correlation id, and
     records corr_id -> attribution WITHOUT the kernel launcher having to walk a
     stack. Op-level line when the op runs on a user thread (forward/main);
     a main-thread "section context" fallback for ops issued on engine/worker
     threads (backward / DDP replicas).
  2. A mock CUPTI kernel-launch callback receives only a correlation id (like the
     real Activity record) and looks up the attribution -- no stack walking.

Compare against the naive baseline (walk the launching thread's stack), which
misses every off-main-thread op.
"""
import os, sys, threading, inspect, itertools
from contextlib import contextmanager
import torch
from torch.utils._python_dispatch import TorchDispatchMode

USER_FILE = os.path.basename(__file__)
MAIN_TID = threading.get_ident()
_INFRA = {"__torch_dispatch__", "_best_user_line", "naive_stackwalk"}

# corr_id -> (attribution, capture_source);  simulates the stamp the C++ callback reads.
_corr = {}
_ids = itertools.count(1)
# main-thread section context (set at backward/step boundaries the main thread owns).
_section = {"line": None, "label": None}


def _best_user_line():
    """Deepest genuine user frame on THIS thread (excludes torch + our infra)."""
    for fr in inspect.stack():
        fn = fr.filename.replace("\\", "/")
        if "site-packages" in fn or "/torch/" in fn or fr.function in _INFRA:
            continue
        if os.path.basename(fr.filename) == USER_FILE:
            return f"{USER_FILE}:{fr.lineno}"
    return None


def naive_stackwalk():
    """Baseline = what today's CUPTI callback does at kernel launch."""
    line = _best_user_line()
    return line if line else f"<MISS on {threading.current_thread().name}>"


@contextmanager
def attribute_section(label, line):
    """A main-thread capture point (e.g. right before loss.backward()). Cheap,
    main-thread-only instrumentation -- the honest analogue of stamping at the
    dispatch boundary the user's code controls."""
    prev = dict(_section)
    _section["line"], _section["label"] = line, label
    try:
        yield
    finally:
        _section.update(prev)


class CorrelatingDispatch(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        corr = next(_ids)
        op_line = _best_user_line()               # correct for main-thread ops
        if op_line is not None:
            _corr[corr] = (op_line, "op-stamp")
        elif _section["line"] is not None:
            _corr[corr] = (_section["line"], f"section:{_section['label']}")
        else:
            _corr[corr] = (None, "unattributed")
        # In real Scalene the CUDA correlation id links this stamp to the Activity
        # record; here we hand (corr, thread, naive) straight to the reporter.
        _log.append((corr, str(func).replace("aten.", "aten::").replace(".default", ""),
                     threading.current_thread().name,
                     threading.get_ident() == MAIN_TID, naive_stackwalk()))
        return func(*args, **(kwargs or {}))


def mock_cupti_callback(corr):
    """Kernel-launch callback: gets ONLY a correlation id, reads the stamp."""
    return _corr.get(corr, (None, "missing"))


_log = []  # (corr, op, thread, is_main, naive_line)


def training_step(x, w):
    with CorrelatingDispatch():
        loss = (x @ w).relu().sum()                       # forward (main thread)
        with attribute_section("backward", f"{USER_FILE}:STEP_backward"):
            loss.backward()                               # backward (engine thread)
        torch.cuda.synchronize()
    return loss


def ddp_replica(x, w):
    with CorrelatingDispatch():
        with attribute_section("replica0", f"{USER_FILE}:STEP_replica_dispatch"):
            r = (x @ w).sum()                             # worker thread launch
            torch.cuda.synchronize()


def main():
    if not torch.cuda.is_available():
        print("CUDA unavailable; run in ml-torch."); sys.exit(1)
    print(f"device: {torch.cuda.get_device_name(0)}  device_count={torch.cuda.device_count()}\n")
    x = torch.randn(512, 512, device="cuda", requires_grad=True)
    w = torch.randn(512, 512, device="cuda", requires_grad=True)

    training_step(x, w)                                    # forward + backward
    t = threading.Thread(target=ddp_replica, args=(x, w), name="ddp-worker-0")
    t.start(); t.join()                                   # DDP replica pattern

    # Report: naive baseline vs mock-CUPTI-by-corr-id.
    print(f"{'corr':<6}{'op':<24}{'exec-thread':<15}{'main?':<7}{'NAIVE (stack-walk)':<26}{'CUPTI-by-corr-id (line / source)'}")
    print("-" * 128)
    naive_ok = corr_ok = 0
    for corr, op, th, is_main, naive in _log:
        line, src = mock_cupti_callback(corr)
        naive_hit = not naive.startswith("<MISS")
        corr_hit = line is not None
        naive_ok += naive_hit; corr_ok += corr_hit
        print(f"{corr:<6}{op:<24}{th:<15}{str(is_main):<7}{naive:<26}{str(line)+'  ['+src+']'}")
    n = len(_log)
    print("-" * 128)
    print(f"\nops: {n}   off-main: {sum(1 for r in _log if not r[3])}")
    print(f"NAIVE stack-walk attributed:        {naive_ok}/{n}")
    print(f"CUPTI-by-correlation-id attributed: {corr_ok}/{n}")


if __name__ == "__main__":
    main()
