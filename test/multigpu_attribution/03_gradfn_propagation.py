"""PoC #3 (v2) — per-branch backward attribution via grad_fn propagation, + DDP.

Key correction over v1: TorchDispatchMode runs BELOW autograd, so grad_fn is not
yet attached to outputs there. We therefore tag grad_fns at the TorchFunctionMode
layer (ABOVE autograd, where grad_fn exists) and register a PREHOOK on each, while
logging the actual aten ops at the TorchDispatchMode layer.

During backward, the autograd engine runs each node on its engine thread; the
node's prehook (fired just before its backward ops) stamps a thread-local line, so
each backward op is attributed to the SPECIFIC forward line that created its node
-- separating two forward branches whose backwards interleave on one engine thread.

Attribution ladder: op-stamp > grad_fn-prop > section-context.
"""
import os, sys, threading, inspect, itertools
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode

USER_FILE = os.path.basename(__file__)
_INFRA = {"__torch_dispatch__", "__torch_function__", "_user_line", "_prehook"}
_tls = threading.local()                 # per-thread backward line (set by prehooks)
_section = {"line": None}                # global main-thread breadcrumb (cross-thread)
_gf_seen = set()
_ids = itertools.count(1)
_log = []
_prehooks_registered = [0]


def _user_line():
    for fr in inspect.stack():
        fn = fr.filename.replace("\\", "/")
        if "site-packages" in fn or "/torch/" in fn or fr.function in _INFRA:
            continue
        if os.path.basename(fr.filename) == USER_FILE:
            return f"{USER_FILE}:{fr.lineno}"
    return None


def _iter_tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for e in x:
            yield from _iter_tensors(e)


def _make_prehook(line):
    def _prehook(grad_outputs):
        _tls.bwd_line = line             # engine thread, just before this node's backward ops
        return None
    return _prehook


class ForwardTagger(TorchFunctionMode):
    """ABOVE autograd: outputs have grad_fn here, so we can tag + prehook them."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        line = _user_line()
        if line is not None:
            for t in _iter_tensors(out):
                gf = getattr(t, "grad_fn", None)
                if gf is not None and id(gf) not in _gf_seen:
                    _gf_seen.add(id(gf))
                    gf.register_prehook(_make_prehook(line))
                    _prehooks_registered[0] += 1
        return out


class OpLogger(TorchDispatchMode):
    """BELOW autograd: sees every aten op (forward AND backward); does attribution."""
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        corr = next(_ids)
        opname = str(func).replace("aten.", "aten::").replace(".default", "")
        line = _user_line()
        if line is not None:
            attribution, source = line, "op-stamp"
        elif getattr(_tls, "bwd_line", None):
            attribution, source = _tls.bwd_line, "grad_fn-prop"
        elif _section["line"]:
            attribution, source = _section["line"], "section-ctx"
        else:
            attribution, source = None, "MISS"
        _log.append((corr, opname, threading.current_thread().name, attribution, source))
        return func(*args, **(kwargs or {}))


def forward_backward(x, w1, w2, label):
    _tls.bwd_line = None
    with OpLogger(), ForwardTagger():
        h1 = x @ w1                                  # BRANCH-A forward  (this line)
        h2 = x @ w2                                  # BRANCH-B forward  (this line)
        loss = (h1.relu() + h2.relu()).sum()         # COMBINE           (this line)
        _section["line"] = f"{USER_FILE}:backward[{label}]"
        loss.backward()
        _section["line"] = None
        torch.cuda.synchronize()


def main():
    if not torch.cuda.is_available():
        print("CUDA unavailable; run in ml-torch."); sys.exit(1)
    print(f"device: {torch.cuda.get_device_name(0)}")
    # record the branch line numbers for the legend
    import linecache
    for off, tag in ((0, "BRANCH-A mm"), (1, "BRANCH-B mm"), (2, "COMBINE")):
        pass
    dev = "cuda"
    x = torch.randn(256, 256, device=dev)
    w1 = torch.randn(256, 256, device=dev, requires_grad=True)
    w2 = torch.randn(256, 256, device=dev, requires_grad=True)

    print("\n=== Scenario 1: main-thread forward + backward (two branches) ===")
    forward_backward(x, w1, w2, "main")

    print("=== Scenario 2: DDP replica on a worker thread ===")
    w1.grad = None; w2.grad = None
    t = threading.Thread(target=forward_backward, args=(x, w1, w2, "ddp0"), name="ddp-worker-0")
    t.start(); t.join()

    from collections import Counter
    print(f"\n{'corr':<5}{'op':<26}{'exec-thread':<15}{'attribution':<32}{'source'}")
    print("-" * 100)
    src = Counter(); bwd_lines = set()
    for corr, op, th, attr, s in _log:
        src[s] += 1
        if s == "grad_fn-prop":
            bwd_lines.add(attr)
        print(f"{corr:<5}{op:<26}{th:<15}{str(attr):<32}{s}")
    print("-" * 100)
    print(f"\nprehooks registered on grad_fns: {_prehooks_registered[0]}")
    print(f"attribution sources: {dict(src)}")
    print(f"distinct forward lines recovered for BACKWARD ops (grad_fn-prop): {sorted(bwd_lines)}")
    print(f"unattributed (MISS): {src.get('MISS', 0)}")


if __name__ == "__main__":
    main()
