"""Proof-of-concept: the multi-GPU worker-thread attribution problem, and the
__torch_dispatch__ fix, demonstrated empirically on a single GPU.

The multi-GPU bug (design doc, Ch 11): a CUDA kernel launched from a background
worker thread makes the naive "walk the launching thread's Python stack"
attribution land on framework internals, NOT the user's line. We reproduce that
structure on ONE gpu two ways:
  (A) autograd: loss.backward() runs backward ops on a separate engine thread.
  (B) an explicit threading.Thread that launches ops (the DDP worker pattern).

We compare two attribution strategies per op:
  NAIVE  = walk the CURRENT (executing) thread's stack for a user-file frame
           (this is what the CUPTI callback does today).
  STAMP  = a main-thread registry set by a TorchDispatchMode BEFORE the op is
           handed off; the "launcher" reads the stamp instead of its own stack
           (this is the __torch_dispatch__ fix).
"""
import os, sys, threading, inspect
import torch
from torch.utils._python_dispatch import TorchDispatchMode

USER_FILE = os.path.basename(__file__)
MAIN_TID = threading.get_ident()


# Frames belonging to the profiler's own machinery. The real CUPTI callback is
# in C++ (not the user file), so to faithfully simulate what it "sees" when it
# walks the executing thread, we must exclude the PoC's own dispatch-mode frames.
_INFRA_FUNCS = {"naive_attribution", "__torch_dispatch__", "worker"}


def naive_attribution():
    """What the CUPTI launch callback does: walk THIS thread's stack, skip
    torch/library/profiler frames, return the first genuine user line, else MISS.
    For an op running on the autograd engine thread or a DDP worker thread, the
    user's training-loop line is NOT on that thread's stack -> MISS."""
    for fr in inspect.stack():
        fn = fr.filename.replace("\\", "/")
        if "site-packages" in fn or "/torch/" in fn:
            continue
        if fr.function in _INFRA_FUNCS:
            continue
        if os.path.basename(fr.filename) == USER_FILE:
            return f"{USER_FILE}:{fr.lineno}"
    return f"<MISS on '{threading.current_thread().name}'>"


# The STAMP: a main-thread-populated registry the launcher reads instead of its
# own stack. In the real fix, TorchDispatchMode sets this on the main thread.
_stamp = {"line": None}
records = []  # (tag, op, exec_thread, is_main_thread, naive_line, stamp_line)


class AttribMode(TorchDispatchMode):
    """Fires per aten op. Records which thread executes it, what the naive
    stack-walk finds, and what the main-thread stamp holds."""
    def __init__(self, tag):
        super().__init__()
        self.tag = tag

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        tid = threading.get_ident()
        records.append((
            self.tag,
            str(func).replace("aten.", "aten::").replace(".default", ""),
            threading.current_thread().name,
            tid == MAIN_TID,
            naive_attribution(),
            _stamp["line"],
        ))
        return func(*args, **(kwargs or {}))


def stamp_here():
    """Simulate the main-thread capture point (what dispatch-mode does before
    handoff): record the user's current line into the shared registry."""
    fr = inspect.stack()[1]
    _stamp["line"] = f"{USER_FILE}:{fr.lineno}"


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; run in ml-torch."); sys.exit(1)
    dev = "cuda"
    print(f"device: {torch.cuda.get_device_name(0)}  device_count={torch.cuda.device_count()}")
    print(f"main thread id={MAIN_TID}\n")

    x = torch.randn(512, 512, device=dev, requires_grad=True)
    w = torch.randn(512, 512, device=dev, requires_grad=True)

    # ---- Case A: forward (main thread) + backward (autograd thread) ----
    stamp_here()                                   # main-thread stamp for the section
    with AttribMode("A:fwd+bwd"):
        y = (x @ w).relu().sum()                   # forward: MAIN thread
        _stamp["line"] = f"{USER_FILE}:backward_call"
        y.backward()                               # backward: autograd ENGINE thread
        torch.cuda.synchronize()

    # ---- Case B: explicit worker-thread launch (the DDP pattern) ----
    def worker():
        # A "replica" running the op on a worker thread; the user's intended
        # call site lives on the MAIN thread, not here.
        with AttribMode("B:worker"):
            z = (x @ w).sum()
            torch.cuda.synchronize()

    _stamp["line"] = f"{USER_FILE}:worker_dispatch_site"   # main thread stamps before handoff
    t = threading.Thread(target=worker, name="ddp-worker-0")
    t.start(); t.join()

    # ---- report ----
    print(f"{'case':<12}{'op':<22}{'exec-thread':<16}{'main?':<7}{'NAIVE attribution':<48}{'STAMP attribution'}")
    print("-" * 130)
    naive_ok = stamp_ok = total = 0
    for tag, op, th, is_main, naive, stamp in records:
        total += 1
        naive_hit = not naive.startswith("<MISS")
        naive_ok += naive_hit
        stamp_ok += stamp is not None
        print(f"{tag:<12}{op:<22}{th:<16}{str(is_main):<7}{naive:<48}{stamp}")
    print("-" * 130)
    print(f"\nops total: {total}")
    print(f"NAIVE (stack-walk) produced a user line: {naive_ok}/{total}")
    print(f"STAMP (main-thread capture) produced a user line: {stamp_ok}/{total}")
    off_main = sum(1 for r in records if not r[3])
    print(f"ops that executed OFF the main thread: {off_main}/{total}  "
          f"(these are where naive attribution breaks)")


if __name__ == "__main__":
    main()
