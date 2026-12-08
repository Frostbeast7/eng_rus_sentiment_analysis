"""Application state shared by all pages."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, Signal

from ..core import analytics, datastore, evaluation
from ..core.models import ModelService
from . import workers


class AppState(QObject):
    loading = Signal(str)                 # message
    data_loaded = Signal(object)          # DataBundle
    load_failed = Signal(str)
    analytics_progress = Signal(int, str)
    analytics_ready = Signal(object)      # dict
    evaluation_progress = Signal(int, str)
    evaluation_ready = Signal(object)     # evaluation dict

    def __init__(self) -> None:
        super().__init__()
        self.bundle: Optional[datastore.DataBundle] = None
        self.analytics: dict = {}
        self.models = ModelService()
        self.busy = False
        self.analytics_busy = False
        self.evaluation_busy = False

    # ---- loading -------------------------------------------------------
    def refresh(self) -> None:
        if self.busy:
            return
        self.busy = True
        self.loading.emit("Loading datasets and results…")
        analytics.clear_memory_caches()
        self.models.clear()
        workers.run(datastore.load_all, on_done=self._loaded, on_error=self._failed)

    def _loaded(self, bundle) -> None:
        self.busy = False
        self.bundle = bundle
        self.data_loaded.emit(bundle)
        self.compute_analytics()

    def _failed(self, msg: str) -> None:
        self.busy = False
        self.load_failed.emit(msg)

    # ---- analytics -----------------------------------------------------
    def compute_analytics(self) -> None:
        if self.bundle is None or self.analytics_busy:
            return
        self.analytics_busy = True
        workers.run(analytics.compute_all, self.bundle.datasets, with_progress=True,
                    on_progress=self.analytics_progress.emit,
                    on_done=self._analytics_done,
                    on_error=lambda m: self._analytics_done({"error": m}))

    def _analytics_done(self, res: dict) -> None:
        self.analytics_busy = False
        self.analytics = res
        self.analytics_ready.emit(res)

    def analytic(self, kind: str, language: str):
        v = self.analytics.get((kind, language))
        return None if isinstance(v, Exception) else v

    def analytic_error(self, kind: str, language: str) -> Optional[str]:
        v = self.analytics.get((kind, language))
        if isinstance(v, Exception):
            return str(v)
        return self.analytics.get("error")

    # ---- evaluation cache -----------------------------------------------
    def build_evaluation(self) -> None:
        if self.evaluation_busy:
            return
        self.evaluation_busy = True

        def job(progress):
            evaluation.build(progress)
            return datastore.load_evaluation_cache()

        workers.run(job, with_progress=True, on_progress=self.evaluation_progress.emit,
                    on_done=self._evaluation_done,
                    on_error=lambda m: (setattr(self, "evaluation_busy", False),
                                        self.evaluation_progress.emit(-1, m)))

    def _evaluation_done(self, ev: dict) -> None:
        self.evaluation_busy = False
        if self.bundle is not None:
            self.bundle.evaluation = ev
        self.evaluation_ready.emit(ev)


state = AppState()
