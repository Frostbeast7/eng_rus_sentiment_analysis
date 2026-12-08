"""Run blocking work (file loading, model loading) off the UI thread."""
from __future__ import annotations

import traceback
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class _Signals(QObject):
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(int, str)


class Task(QRunnable):
    """Call ``fn(*args, **kwargs)``; if ``with_progress`` the function also
    receives a ``progress(pct, message)`` callback as keyword argument."""

    def __init__(self, fn: Callable, *args, with_progress: bool = False, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()
        if with_progress:
            self.kwargs["progress"] = lambda p, m: self.signals.progress.emit(int(p), str(m))
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # report to UI
            msg = str(exc) or type(exc).__name__
            self.signals.error.emit(msg + "\n\n" + traceback.format_exc(limit=3))
            return
        self.signals.finished.emit(result)


_live: set = set()


def run(fn: Callable, *args, on_done=None, on_error=None, on_progress=None,
        with_progress: bool = False, **kwargs) -> Task:
    task = Task(fn, *args, with_progress=with_progress, **kwargs)
    _live.add(task.signals)   # keep signal object alive until delivery
    if on_done:
        task.signals.finished.connect(on_done)
    if on_error:
        task.signals.error.connect(on_error)
    if on_progress:
        task.signals.progress.connect(on_progress)
    task.signals.finished.connect(lambda *_: _live.discard(task.signals))
    task.signals.error.connect(lambda *_: _live.discard(task.signals))
    QThreadPool.globalInstance().start(task)
    return task
