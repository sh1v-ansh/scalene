"""Source propagation and lifetime tests; no CUDA or torch.profiler required."""

import gc
import threading

import pytest

torch = pytest.importorskip("torch")

from scalene.scalene_cupti_torch import CUPTITorchAttribution


class Backend:
    def __init__(self):
        self.tls = threading.local()
        self.events = []
        self.sessions = []

    def new_source_session(self):
        session = [True]
        self.sessions.append(session)
        return session

    def end_source_session(self, session):
        session[0] = False

    def push_source_context(self, session, filename, lineno, source):
        stack = getattr(self.tls, "stack", None)
        if stack is None:
            stack = self.tls.stack = []
        token = len(stack)
        stack.append((session, filename, lineno, source))
        self.events.append((threading.get_ident(), filename, lineno, source))
        return token

    def pop_source_context(self, token):
        del self.tls.stack[token:]


def context(backend):
    return CUPTITorchAttribution(backend, lambda filename: filename == __file__)


def test_backward_preserves_two_forward_locations_and_restores_context():
    backend = Backend()
    x = torch.ones(3)
    a = torch.ones(3, requires_grad=True)
    b = torch.ones(3, requires_grad=True)
    with context(backend):
        one = x * a
        one_line = __import__("sys")._getframe().f_lineno - 1
        two = x * b
        two_line = __import__("sys")._getframe().f_lineno - 1
        (one.sum() + two.sum()).backward()
        assert not getattr(backend.tls, "stack", [])
    backward = {line for _, _, line, kind in backend.events if kind == "torch_backward"}
    assert {one_line, two_line} <= backward
    assert all(not session[0] for session in backend.sessions)


def test_hooks_are_removed_when_context_exits_with_live_graph():
    backend = Backend()
    x = torch.ones(3, requires_grad=True)
    with context(backend):
        y = x.square()
    count = len(backend.events)
    y.sum().backward()
    assert len(backend.events) == count
    assert torch.equal(x.grad, torch.full_like(x, 2))


def test_completed_graphs_do_not_accumulate_handles():
    backend = Backend()
    x = torch.ones(3, requires_grad=True)
    with context(backend) as adapter:
        for _ in range(100):
            y = x.square().sum()
            y.backward()
            del y
            x.grad = None
        gc.collect()
        assert len(adapter._handles) < 10


def test_operation_exception_restores_forward_context():
    backend = Backend()
    with pytest.raises(RuntimeError):
        with context(backend):
            torch.ones(2) @ torch.ones(3)
    assert not getattr(backend.tls, "stack", [])
    assert all(not session[0] for session in backend.sessions)


def test_two_threads_use_independent_context_stacks():
    backend = Backend()
    failures = []
    barrier = threading.Barrier(2)

    def work():
        try:
            with context(backend):
                x = torch.ones(4, requires_grad=True)
                barrier.wait(timeout=10)
                (x * x).sum().backward()
                assert not getattr(backend.tls, "stack", [])
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not failures
    assert len({tid for tid, _, _, _ in backend.events}) >= 2


def test_old_backend_has_an_actionable_error():
    with pytest.raises(RuntimeError, match="Rebuild"):
        with context(object()):
            pass


def test_nested_context_is_rejected_without_disturbing_outer_context():
    backend = Backend()
    with context(backend):
        with pytest.raises(RuntimeError, match="Nested"):
            with context(backend):
                pass
        x = torch.ones(3, requires_grad=True)
        x.square().sum().backward()
        assert not getattr(backend.tls, "stack", [])


def test_retained_graph_can_run_backward_twice():
    backend = Backend()
    x = torch.ones(3, requires_grad=True)
    with context(backend):
        y = x.square().sum()
        y.backward(retain_graph=True)
        first = sum(kind == "torch_backward" for _, _, _, kind in backend.events)
        y.backward()
        second = sum(kind == "torch_backward" for _, _, _, kind in backend.events)
        assert second == 2 * first
        assert first > 0
        assert not getattr(backend.tls, "stack", [])


def test_failed_backward_invalidates_session_and_adapter_can_be_reentered():
    backend = Backend()
    adapter = context(backend)

    def fail(_grad_outputs):
        raise RuntimeError("deliberate backward failure")

    with pytest.raises(RuntimeError, match="deliberate"):
        with adapter:
            x = torch.ones(3, requires_grad=True)
            y = x.square()
            handle = y.grad_fn.register_prehook(fail)
            y.sum().backward()
    handle.remove()
    assert not backend.sessions[0][0]
    backend.events.clear()
    with adapter:
        z = torch.ones(3, requires_grad=True).square().sum()
        assert all(kind != "torch_backward" for _, _, _, kind in backend.events)
        z.backward()
    assert all(not session[0] for session in backend.sessions)


def test_kernel_provenance_is_aggregated_and_cleared():
    from scalene.scalene_statistics import GPUStatistics

    stats = GPUStatistics()
    stats.record_kernel("demo.py", 12, 100, meta={"attribution_source": "torch_backward"})
    stats.record_kernel("demo.py", 12, 200, meta={"attribution_source": "other_thread_heuristic"})
    assert sum(stats.gpu_attribution_sources["demo.py"][12].values()) == 2
    assert stats.gpu_attribution_sources["demo.py"][12]["torch_backward"] == 1
    stats.clear()
    assert not stats.gpu_attribution_sources


def test_source_mode_does_not_start_pytorch_profiler(monkeypatch):
    from scalene.scalene_torch import TorchProfiler, set_cupti_gpu_profiling_active

    def forbidden(*args, **kwargs):
        raise AssertionError("CUPTI source attribution must not start torch.profiler")

    monkeypatch.setattr(torch.profiler, "profile", forbidden)
    set_cupti_gpu_profiling_active(True, source_attribution=True)
    try:
        profiler = TorchProfiler()
        profiler.start()
        assert profiler._profiler is None
    finally:
        set_cupti_gpu_profiling_active(False)
