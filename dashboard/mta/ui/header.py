from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from .. import APP_NAME
from . import icons
from .theme import themes
from .widgets import label


class _ClickFrame(QFrame):
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class Header(QFrame):
    language_changed = Signal(str)
    refresh_clicked = Signal()
    status_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Header")
        self.setFixedHeight(68)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(28, 8, 20, 8)
        lay.setSpacing(12)

        col = QVBoxLayout()
        col.setSpacing(0)
        self.eyebrow = label(APP_NAME, "HeaderEyebrow")
        self.title = label("Overview", "HeaderTitle")
        col.addWidget(self.eyebrow)
        col.addWidget(self.title)
        lay.addLayout(col, 1)

        # dataset status pill
        self.pill = _ClickFrame()
        self.pill.setObjectName("StatusPill")
        self.pill.setCursor(Qt.PointingHandCursor)
        self.pill.setToolTip("Click to see which project files were loaded")
        pl = QHBoxLayout(self.pill)
        pl.setContentsMargins(12, 0, 12, 0)
        pl.setSpacing(6)
        self.dot = QLabel("●")
        self.status = QLabel("Loading…")
        pl.addWidget(self.dot)
        pl.addWidget(self.status)
        self.pill.setFixedHeight(28)
        self.pill.clicked.connect(self.status_clicked.emit)
        self.pill.setMinimumWidth(120)
        lay.addWidget(self.pill)
        self._status_kind = "busy"

        # language selector
        self.lang_wrap = QWidget()
        ll = QHBoxLayout(self.lang_wrap)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        self.lang_icon = QLabel()
        ll.addWidget(self.lang_icon)
        self.lang = QComboBox()
        self.lang.setMinimumWidth(140)
        self.lang.setToolTip("Language shown on this page")
        self.lang.currentTextChanged.connect(self._lang_changed)
        ll.addWidget(self.lang)
        lay.addWidget(self.lang_wrap)
        self._suppress = False

        self.theme_btn = QPushButton()
        self.theme_btn.setObjectName("IconButton")
        self.theme_btn.setToolTip("Toggle light / dark theme")
        self.theme_btn.setIconSize(QSize(18, 18))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(themes.toggle)
        lay.addWidget(self.theme_btn)

        self.refresh_btn = QPushButton(" Refresh data")
        self.refresh_btn.setIconSize(QSize(16, 16))
        self.refresh_btn.setToolTip("Reload all datasets, results and caches from disk")
        self.refresh_btn.setCursor(Qt.PointingHandCursor)
        self.refresh_btn.clicked.connect(self.refresh_clicked.emit)
        lay.addWidget(self.refresh_btn)

        themes.changed.connect(self._paint)
        self._paint()

    # ------------------------------------------------------------------
    def _paint(self, *_) -> None:
        t = themes.theme
        self.theme_btn.setIcon(icons.icon("sun" if t.is_dark else "moon", t.text, 18))
        self.refresh_btn.setIcon(icons.icon("refresh", t.text, 16))
        self.lang_icon.setPixmap(icons.pixmap("globe", t.text_muted, 16))
        self.set_status(self.status.text(), self._status_kind)

    def set_title(self, title: str) -> None:
        self.title.setText(title)

    def set_status(self, text: str, kind: str) -> None:
        """kind: ok | warn | error | busy"""
        t = themes.theme
        self._status_kind = kind
        color = {"ok": t.success, "warn": t.warning, "error": t.error, "busy": t.accent2}[kind]
        self.dot.setStyleSheet(f"color:{color}; font-size:9pt;")
        self.status.setText(text)

    def set_languages(self, options: Optional[Sequence[str]], current: Optional[str]) -> None:
        self._suppress = True
        self.lang.clear()
        if options:
            self.lang.addItems(list(options))
            if current in options:
                self.lang.setCurrentText(current)
        self.lang_wrap.setVisible(bool(options))
        self._suppress = False

    def _lang_changed(self, text: str) -> None:
        if not self._suppress and text:
            self.language_changed.emit(text)
