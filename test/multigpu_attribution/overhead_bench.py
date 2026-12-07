"""Measure the wall-time overhead of __torch_dispatch__ / __torch_function__
interception on a real model (ResNet-18 fwd+bwd) on the 4060.

Answers: is per-op Python interception cheap enough for Scalene's ~10-25% budget?
Compares:
  baseline            -- no interception
  dispatch (count)    -- TorchDispatchMode, callback just counts ops (raw mode cost)
  dispatch + slow attr-- + inspect.stack() per op (what the PoC used)
  dispatch + fast attr-- + sys._getframe() manual walk per op (production-style)
  dual + prehooks     -- + TorchFunctionMode grad_fn tagging + prehooks
"""
import os, sys, time, inspect, threading
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
from torchvision.models import resnet18

USER = os.path.basename(__file__)
_n = [0]
_tls = threading.local()


def op_stamp_slow():
    for fr in inspect.stack():
        fn = fr.filename.replace("\\", "/")
        if "site-packages" in fn or "/torch/" in fn:
            continue
        return f"{os.path.basename(fr.filename)}:{fr.lineno}"
    return None


def op_stamp_fast():
    f = sys._getframe(2)
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        if "site-packages" not in fn and "/torch/" not in fn:
            return f"{os.path.basename(fn)}:{f.f_lineno}"
        f = f.f_back
    return None


class CountMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        _n[0] += 1
        return func(*args, **(kwargs or {}))


class SlowMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        _ = op_stamp_slow(); _n[0] += 1
        return func(*args, **(kwargs or {}))


class FastMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        _ = op_stamp_fast(); _n[0] += 1
        return func(*args, **(kwargs or {}))


_seen = set()
def _prehook(g): _tls.l = 1; return None
class Tagger(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.grad_fn is not None and id(out.grad_fn) not in _seen:
            _seen.add(id(out.grad_fn)); out.grad_fn.register_prehook(_prehook)
        return out


def run_once(model, x):
    model.zero_grad(set_to_none=True)
    loss = model(x).sum()
    loss.backward()
    torch.cuda.synchronize()


def bench(label, ctx_factory, model, x, iters=20, warmup=5):
    for _ in range(warmup):
        if ctx_factory is None:
            run_once(model, x)
        else:
            with ctx_factory():
                run_once(model, x)
    torch.cuda.synchronize()
    _n[0] = 0
    t0 = time.perf_counter()
    for _ in range(iters):
        if ctx_factory is None:
            run_once(model, x)
        else:
            with ctx_factory():
                run_once(model, x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1000.0
    return dt, _n[0] // iters if _n[0] else 0


def main():
    if not torch.cuda.is_available():
        print("no cuda"); sys.exit(1)
    print(f"device: {torch.cuda.get_device_name(0)}")
    dev = "cuda"
    model = resnet18(weights=None).to(dev).train()
    x = torch.randn(16, 3, 224, 224, device=dev)

    base, _ = bench("baseline", None, model, x)
    import contextlib
    d_cnt, nops = bench("dispatch-count", CountMode, model, x)
    d_slow, _ = bench("dispatch-slow", SlowMode, model, x)
    d_fast, _ = bench("dispatch-fast", FastMode, model, x)
    def dual():
        return _Dual()
    class _Dual:
        def __enter__(self):
            self.a = FastMode(); self.b = Tagger()
            self.a.__enter__(); self.b.__enter__(); return self
        def __exit__(self, *e):
            self.b.__exit__(*e); self.a.__exit__(*e)
    d_dual, _ = bench("dual", dual, model, x)

    print(f"\nResNet-18 fwd+bwd, batch 16, aten ops/iter ≈ {nops}\n")
    print(f"{'config':<26}{'ms/iter':>10}{'overhead':>12}")
    print("-" * 48)
    for label, ms in [("baseline", base), ("dispatch (count only)", d_cnt),
                      ("dispatch + inspect.stack", d_slow),
                      ("dispatch + fast frame-walk", d_fast),
                      ("dual mode + prehooks", d_dual)]:
        ov = (ms / base - 1.0) * 100.0
        print(f"{label:<26}{ms:>10.2f}{ov:>+11.0f}%")


if __name__ == "__main__":
    main()
