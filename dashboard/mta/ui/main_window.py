from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QMainWindow, QMessageBox,
                               QStackedWidget, QVBoxLayout, QWidget)

from .. import APP_NAME, config
from .header import Header
from .pages import PAGES
from .sidebar import Sidebar
from .state import state
from .theme import themes


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1480, 920)
        self.setMinimumSize(1180, 720)
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.sidebar = Sidebar()
        root.addWidget(self.sidebar)
        right = QWidget()
        right.setObjectName("Workspace")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        self.header = Header()
        rl.addWidget(self.header)
        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        root.addWidget(right, 1)
        self.setCentralWidget(central)

        self.pages = {}
        for key, cls in PAGES.items():
            p = cls()
            self.pages[key] = p
            self.stack.addWidget(p)

        self.sidebar.navigate.connect(self.show_page)
        self.header.language_changed.connect(self._language)
        self.header.refresh_clicked.connect(state.refresh)
        self.header.status_clicked.connect(self._status_details)
        themes.changed.connect(lambda _t: themes.apply(QApplication.instance()))

        state.loading.connect(lambda m: (self.header.set_status("Loading data…", "busy"),
                                         self.header.refresh_btn.setEnabled(False)))
        state.data_loaded.connect(self._loaded)
        state.load_failed.connect(self._load_failed)
        state.analytics_progress.connect(self._analytics_progress)
        state.analytics_ready.connect(lambda _r: self._loaded(state.bundle))
        state.evaluation_ready.connect(lambda _e: self._loaded(state.bundle))
        self.show_page("overview")

    # ------------------------------------------------------------------
    def show_page(self, key: str) -> None:
        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        self.sidebar.select(key)
        self.header.set_title(page.title)
        self.header.set_languages(page.languages, page.language)

    def _language(self, lang: str) -> None:
        page = self.stack.currentWidget()
        page.set_language(lang)

    def _loaded(self, b) -> None:
        self.header.refresh_btn.setEnabled(True)
        if b is None:
            return
        data_missing = [s for s in b.statuses if not s.ok and "dataset" in s.label.lower()]
        other = [s for s in b.statuses if not s.ok and s not in data_missing
                 and "Evaluation cache" not in s.label]
        n = sum(len(d) for d in b.datasets.values() if d is not None)
        if data_missing:
            self.header.set_status(f"{len(data_missing)} dataset(s) missing", "error")
        elif other:
            self.header.set_status(f"{n:,} reviews · {len(other)} file(s) missing", "warn")
        elif state.analytics_busy:
            self.header.set_status(f"{n:,} reviews · computing analytics…", "busy")
        else:
            self.header.set_status(f"{n:,} reviews loaded", "ok")

    def _analytics_progress(self, p: int, msg: str) -> None:
        if state.bundle is not None:
            self.header.set_status(f"Analytics {p}% · {msg}", "busy")

    def _load_failed(self, msg: str) -> None:
        self.header.refresh_btn.setEnabled(True)
        self.header.set_status("Loading failed", "error")
        QMessageBox.critical(self, "Could not load project data", msg.split("\n\nTraceback")[0])

    def _status_details(self) -> None:
        b = state.bundle
        if b is None:
            return
        lines = [f"Project folder:\n{config.PROJECT_ROOT}\n"]
        for s in b.statuses:
            mark = "✔" if s.ok else "✖"
            extra = f"  ({s.rows:,} rows)" if s.ok and s.rows is not None else (
                f"  — {s.message}" if s.message else "")
            lines.append(f"{mark}  {s.label}: {s.path.name}{extra}")
        box = QMessageBox(self)
        box.setWindowTitle("Data sources")
        box.setText("\n".join(lines))
        box.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.exec()
