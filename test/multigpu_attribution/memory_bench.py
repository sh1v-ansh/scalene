"""Measure HOST memory growth of the interception approach over many iterations.
Concern: unbounded structures (per-op log, a growing id(grad_fn) 'seen' set, an
uncleared correlation map) leak. Compare a NAIVE impl vs a BOUNDED one.
"""
import os, gc, sys, torch, psutil
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
from torchvision.models import resnet18

proc = psutil.Process()
def rss_mb(): return proc.memory_info().rss / 1e6

# ---- NAIVE: grows a per-op log + a per-iteration id(grad_fn) 'seen' set ----
naive_log = []
naive_seen = set()
class NaiveDisp(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        naive_log.append((str(func), id(types)))          # unbounded log
        return func(*args, **(kwargs or {}))
class NaiveTag(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.grad_fn is not None and id(out.grad_fn) not in naive_seen:
            naive_seen.add(id(out.grad_fn))               # grows forever (ids never removed)
            out.grad_fn.register_prehook(lambda g: None)
        return out

# ---- BOUNDED: fold into a per-line dict (size = #source lines); no seen set ----
line_stats = {}
class BoundedDisp(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        line_stats["agg"] = line_stats.get("agg", 0) + 1  # O(#lines), bounded
        return func(*args, **(kwargs or {}))
class BoundedTag(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.grad_fn is not None:
            out.grad_fn.register_prehook(lambda g: None)  # no 'seen'; GC frees with the graph
        return out


def run_iters(model, x, iters, disp=None, tag=None):
    import contextlib
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        if disp is None:
            loss = model(x).sum(); loss.backward()
        else:
            with disp(), tag():
                loss = model(x).sum(); loss.backward()
        torch.cuda.synchronize()


def measure(label, model, x, disp, tag, iters=80):
    gc.collect()
    run_iters(model, x, 5, disp, tag)     # warmup / one-time allocations
    gc.collect()
    before = rss_mb()
    run_iters(model, x, iters, disp, tag)
    gc.collect()
    after = rss_mb()
    print(f"{label:<34}{before:>9.1f}{after:>9.1f}{after-before:>+10.1f}   ({(after-before)/iters*1000:+.0f} KB/iter)")


def main():
    if not torch.cuda.is_available():
        print("no cuda"); sys.exit(1)
    print(f"device: {torch.cuda.get_device_name(0)}  (host RSS in MB, 80 iters)\n")
    model = resnet18(weights=None).cuda().train()
    x = torch.randn(16, 3, 224, 224, device="cuda")
    print(f"{'config':<34}{'before':>9}{'after':>9}{'growth':>10}")
    print("-" * 72)
    measure("baseline (no interception)", model, x, None, None)
    measure("NAIVE (growing log + seen set)", model, x, NaiveDisp, NaiveTag)
    print(f"   [naive] log entries={len(naive_log)}, seen-set size={len(naive_seen)}")
    measure("BOUNDED (per-line agg, no seen)", model, x, BoundedDisp, BoundedTag)
    print(f"   [bounded] line_stats keys={len(line_stats)}")


if __name__ == "__main__":
    main()
