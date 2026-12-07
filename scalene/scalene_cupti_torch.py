"""Opt-in PyTorch source propagation for the direct CUPTI collector.

No torch.profiler is started. Importing this module does not import PyTorch.
Python operation interception has measurable cost; this is never enabled by default.
"""

from __future__ import annotations

import contextlib
import itertools
import sys
import threading
import weakref
from typing import Any, Callable, Iterator

_SESSION_IDS = itertools.count(1)
_NODE_KEY = "_scalene_cupti_source_hooks"
_ACTIVE_CONTEXT = threading.local()


class CUPTITorchAttribution:
    """Propagate forward source locations through autograd into CUDA callbacks.

    Enter a separate instance in each Python thread that submits work. Native
    backward threads receive their source context through node pre/post hooks.
    CUDA graphs and compiled/fused graphs are not covered by this adapter.
    """

    def __init__(self, backend: Any, should_trace: Callable[[str], bool]) -> None:
        self.backend = backend
        self.should_trace = should_trace
        self._tls = threading.local()
        self._handles: weakref.WeakSet[Any] = weakref.WeakSet()
        self._session_id = next(_SESSION_IDS)
        self._session: Any = None
        self._enabled = False
        self._modes: Any = None

    def _line(self) -> tuple[str, int] | None:
        frame = sys._getframe(1)
        try:
            while frame is not None:
                filename = frame.f_code.co_filename
                if filename != __file__ and self.should_trace(filename):
                    return filename, frame.f_lineno
                frame = frame.f_back
            return None
        finally:
            del frame

    @contextlib.contextmanager
    def _scope(self, line: tuple[str, int] | None, source: str) -> Iterator[None]:
        if line is None:
            yield
            return
        token = self.backend.push_source_context(self._session, *line, source)
        try:
            yield
        finally:
            self.backend.pop_source_context(token)

    def _tag(self, value: Any, line: tuple[str, int] | None, torch: Any) -> None:
        if line is None:
            return
        if isinstance(value, dict):
            for item in value.values():
                self._tag(item, line, torch)
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                self._tag(item, line, torch)
            return
        if not isinstance(value, torch.Tensor):
            return
        node = value.grad_fn
        if node is None:
            return
        previous = node.metadata.get(_NODE_KEY)
        if previous is not None:
            if previous[0] == self._session_id:
                return
            for handle in previous[1:]:
                handle.remove()
        owner_ref = weakref.ref(self)
        # One stack per node and executing thread, including reentrant backward.
        tokens = threading.local()

        def before(_grad_outputs: Any) -> None:
            owner = owner_ref()
            if owner is not None and owner._enabled:
                stack = getattr(tokens, "stack", None)
                if stack is None:
                    stack = tokens.stack = []
                token = owner.backend.push_source_context(
                    owner._session, *line, "torch_backward"
                )
                stack.append(token)
                current = getattr(owner._tls, "backward", None)
                if current is None:
                    current = owner._tls.backward = []
                current.append(line)

        def after(_grad_inputs: Any, _grad_outputs: Any) -> None:
            owner = owner_ref()
            stack = getattr(tokens, "stack", None)
            if owner is not None and owner._enabled and stack:
                owner.backend.pop_source_context(stack.pop())
                owner._tls.backward.pop()

        pre = node.register_prehook(before)
        post = node.register_hook(after)
        # The graph owns the handles. The adapter keeps only weak references, so
        # completed training graphs do not accumulate in an id-set or event log.
        node.metadata[_NODE_KEY] = (self._session_id, pre, post)
        self._handles.add(pre)
        self._handles.add(post)

    def __enter__(self) -> CUPTITorchAttribution:
        if self._enabled or getattr(_ACTIVE_CONTEXT, "owner", None) is not None:
            raise RuntimeError("Nested attribution contexts on one thread are unsupported")
        try:
            import torch
            from torch.overrides import TorchFunctionMode
            from torch.utils._python_dispatch import TorchDispatchMode
        except ImportError as exc:
            raise RuntimeError("PyTorch attribution requires an installed PyTorch") from exc
        for name in ("new_source_session", "end_source_session",
                     "push_source_context", "pop_source_context"):
            if not callable(getattr(self.backend, name, None)):
                raise RuntimeError("Rebuild the CUPTI backend to enable torch attribution")
        owner = self

        class ForwardTagger(TorchFunctionMode):
            def __torch_function__(self, func: Any, types: Any,
                                   args: tuple = (), kwargs: Any = None) -> Any:
                backward = getattr(owner._tls, "backward", [])
                line = backward[-1] if backward else owner._line()
                source = "torch_backward" if backward else "torch_forward"
                with owner._scope(line, source):
                    out = func(*args, **(kwargs or {}))
                if not backward:
                    owner._tag(out, line, torch)
                return out

        class DispatchTagger(TorchDispatchMode):
            def __torch_dispatch__(self, func: Any, types: Any,
                                   args: tuple = (), kwargs: Any = None) -> Any:
                backward = getattr(owner._tls, "backward", [])
                line = backward[-1] if backward else owner._line()
                source = "torch_backward" if backward else "torch_dispatch"
                with owner._scope(line, source):
                    return func(*args, **(kwargs or {}))

        self._session_id = next(_SESSION_IDS)
        self._tls = threading.local()
        self._session = self.backend.new_source_session()
        self._enabled = True
        _ACTIVE_CONTEXT.owner = self
        self._modes = contextlib.ExitStack()
        try:
            self._modes.enter_context(DispatchTagger())
            self._modes.enter_context(ForwardTagger())
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            if self._modes is not None:
                self._modes.__exit__(*exc)
        finally:
            self._enabled = False
            if getattr(_ACTIVE_CONTEXT, "owner", None) is self:
                _ACTIVE_CONTEXT.owner = None
            if self._session is not None:
                self.backend.end_source_session(self._session)
            for handle in list(self._handles):
                handle.remove()
            self._handles.clear()
