from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from ..state import state
from ..widgets import EmptyState


class BasePage(QScrollArea):
    """Scrollable page. Subclasses build UI in ``build`` and fill it in
    ``on_data`` / ``on_analytics``. ``languages`` declares the options shown
    in the header language selector (None hides it)."""

    title = "Page"
    languages: Optional[Sequence[str]] = None
    default_language: Optional[str] = None
    scrollable = True

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        if not self.scrollable:
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.root = QWidget()
        self.root.setObjectName("Workspace")
        self.lay = QVBoxLayout(self.root)
        self.lay.setContentsMargins(28, 22, 28, 28)
        self.lay.setSpacing(18)
        self.setWidget(self.root)
        self.language = self.default_language or (self.languages[0] if self.languages else None)
        self.loading = EmptyState("Loading project data…", "Reading datasets and results from disk.",
                                  "database")
        self.lay.addWidget(self.loading)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(18)
        self.lay.addWidget(self.content, 1)
        self.content.hide()
        self._built = False
        state.data_loaded.connect(self._data)
        state.analytics_ready.connect(self._analytics)
        state.loading.connect(self._loading)

    # helpers ------------------------------------------------------------
    @staticmethod
    def row(*widgets, stretch: Optional[Sequence[int]] = None, spacing: int = 18) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(spacing)
        for i, w in enumerate(widgets):
            h.addWidget(w, stretch[i] if stretch else 1)
        return h

    @staticmethod
    def grid(widgets, cols: int, spacing: int = 16) -> QGridLayout:
        g = QGridLayout()
        g.setSpacing(spacing)
        for i, w in enumerate(widgets):
            g.addWidget(w, i // cols, i % cols)
        for c in range(cols):
            g.setColumnStretch(c, 1)
        return g

    # lifecycle -----------------------------------------------------------
    def _loading(self, msg: str) -> None:
        if not self._built:
            self.loading.set("Loading project data…", msg)

    def _data(self, bundle) -> None:
        if not self._built:
            self.build()
            self._built = True
            self.loading.hide()
            self.content.show()
        self.on_data(bundle)
        if state.analytics:
            self.on_analytics(state.analytics)

    def _analytics(self, res) -> None:
        if self._built:
            self.on_analytics(res)

    def set_language(self, lang: str) -> None:
        self.language = lang
        if self._built and state.bundle is not None:
            self.on_language(lang)

    # overridables --------------------------------------------------------
    def build(self) -> None: ...

    def on_data(self, bundle) -> None: ...

    def on_analytics(self, res) -> None: ...

    def on_language(self, lang: str) -> None:
        self.on_data(state.bundle)
