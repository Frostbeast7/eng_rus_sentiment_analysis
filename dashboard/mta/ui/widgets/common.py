"""Reusable building blocks: cards, KPI tiles, banners, badges, segmented control."""
from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGraphicsDropShadowEffect, QHBoxLayout,
                               QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget)
from PySide6.QtGui import QColor

from .. import icons
from ..charts import Chart
from ..theme import themes


def label(text: str = "", obj: str = "", wrap: bool = False, selectable: bool = False) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    if selectable:
        lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


def hline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet("background: rgba(127,127,127,0.18);")
    return f


def clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def _restyle(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)


class Card(QFrame):
    """White rounded panel with optional title / subtitle and a body layout."""

    def __init__(self, title: str = "", subtitle: str = "", parent=None, padding: int = 18):
        super().__init__(parent)
        self.setObjectName("Card")
        shadow = QGraphicsDropShadowEffect(self, blurRadius=18, xOffset=0, yOffset=2)
        shadow.setColor(QColor(17, 24, 39, 14))
        self.setGraphicsEffect(shadow)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(padding, padding - 2, padding, padding)
        self._outer.setSpacing(10)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.title_label = self.subtitle_label = None
        if title or subtitle:
            col = QVBoxLayout()
            col.setSpacing(2)
            if title:
                self.title_label = label(title, "CardTitle")
                col.addWidget(self.title_label)
            self.subtitle_label = label(subtitle, "CardSubtitle", wrap=True)
            self.subtitle_label.setVisible(bool(subtitle))
            col.addWidget(self.subtitle_label)
            self.header.addLayout(col, 1)
            self._outer.addLayout(self.header)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        self._outer.addLayout(self.body, 1)

    def add_header_widget(self, w: QWidget) -> None:
        if self.header.parent() is None:
            self._outer.insertLayout(0, self.header)
        self.header.addWidget(w, 0, Qt.AlignTop)

    def set_subtitle(self, text: str) -> None:
        if self.subtitle_label is not None:
            self.subtitle_label.setText(text)
            self.subtitle_label.setVisible(bool(text))


class ChartCard(Card):
    def __init__(self, title: str, subtitle: str = "", height: int = 280, parent=None):
        super().__init__(title, subtitle, parent)
        self.chart = Chart(height=height)
        self.body.addWidget(self.chart, 1)

    def set_renderer(self, fn) -> None:
        self.chart.set_renderer(fn)


class KpiCard(Card):
    def __init__(self, title: str, icon_name: str = "", accent: Optional[str] = None, parent=None):
        super().__init__(parent=parent, padding=16)
        self._icon_name, self._accent = icon_name, accent
        top = QHBoxLayout()
        self.title = label(title, "KpiLabel")
        top.addWidget(self.title, 1)
        self.icon = QLabel()
        top.addWidget(self.icon, 0, Qt.AlignRight)
        self.body.addLayout(top)
        self.value = label("—", "KpiValue")
        self.body.addWidget(self.value)
        self.foot = label("", "KpiFoot", wrap=True)
        self.body.addWidget(self.foot)
        self.body.setSpacing(4)
        self.setMinimumHeight(112)
        themes.changed.connect(self._paint_icon)
        self._paint_icon()

    def _paint_icon(self, *_) -> None:
        if not self._icon_name:
            return
        t = themes.theme
        color = self._accent or t.accent
        self.icon.setPixmap(icons.pixmap(self._icon_name, color, 20))

    def set(self, value: str, foot: str = "", accent: Optional[str] = None) -> None:
        self.value.setText(value)
        self.foot.setText(foot)
        if accent is not None:
            self._accent = accent
            self._paint_icon()


class InsightBox(QFrame):
    def __init__(self, title: str = "Interpretation", parent=None):
        super().__init__(parent)
        self.setObjectName("Insight")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(4)
        lay.addWidget(label(title.upper(), "InsightTitle"))
        self.text = label("", wrap=True, selectable=True)
        self.text.setTextFormat(Qt.RichText)
        lay.addWidget(self.text)

    def set_text(self, text: str) -> None:
        self.text.setText(text)


class Banner(QFrame):
    """Inline notice. kind: info | warn | error"""

    def __init__(self, text: str = "", kind: str = "info", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)
        self.icon = QLabel()
        self.icon.setFixedWidth(20)
        lay.addWidget(self.icon, 0, Qt.AlignTop)
        self.text = label(text, wrap=True, selectable=True)
        self.text.setTextFormat(Qt.RichText)
        lay.addWidget(self.text, 1)
        self.extra = QHBoxLayout()
        lay.addLayout(self.extra)
        self.kind = kind
        themes.changed.connect(self._retheme)
        self.set_kind(kind)

    def _retheme(self, *_) -> None:
        self.set_kind(self.kind)

    def set_kind(self, kind: str) -> None:
        self.kind = kind
        t = themes.theme
        self.setObjectName({"info": "Banner", "warn": "BannerWarn", "error": "BannerError"}[kind])
        name, color = {"info": ("about", t.accent), "warn": ("alert", t.warning),
                       "error": ("x", t.error)}[kind]
        self.icon.setPixmap(icons.pixmap(name, color, 18))
        _restyle(self)

    def set(self, text: str, kind: Optional[str] = None) -> None:
        self.text.setText(text)
        if kind:
            self.set_kind(kind)


class Badge(QLabel):
    def __init__(self, text: str = "", color: Optional[str] = None, parent=None):
        super().__init__(text, parent)
        self.setObjectName("Badge")
        self._color = color
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        themes.changed.connect(self._apply)
        self._apply()

    def set(self, text: str, color: Optional[str] = None) -> None:
        self.setText(text)
        self._color = color
        self._apply()

    def _apply(self, *_) -> None:
        c = QColor(self._color or themes.theme.accent)
        bg = f"rgba({c.red()},{c.green()},{c.blue()},0.14)"
        fg = c.lighter(135).name() if themes.theme.is_dark else c.darker(115).name()
        self.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:9px; padding:2px 9px;"
                           f"font-size:8.5pt; font-weight:600;")


class SectionHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(label(title, "SectionTitle"))
        if subtitle:
            lay.addWidget(label(subtitle, "SectionSub", wrap=True))


class Segmented(QWidget):
    """Compact segmented button group emitting the selected option text."""

    changed = Signal(str)

    def __init__(self, options: Sequence[str], current: Optional[str] = None, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for i, opt in enumerate(options):
            b = QPushButton(opt)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setObjectName("SegmentFirst" if i == 0 else "SegmentLast" if i == len(options) - 1
                            else "Segment")
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[opt] = b
            b.clicked.connect(lambda _c=False, o=opt: self.changed.emit(o))
        self.set_value(current or options[0], emit=False)

    def value(self) -> str:
        for k, b in self.buttons.items():
            if b.isChecked():
                return k
        return ""

    def set_value(self, v: str, emit: bool = True) -> None:
        if v in self.buttons:
            self.buttons[v].setChecked(True)
            if emit:
                self.changed.emit(v)


class EmptyState(QFrame):
    """Centered message for missing files / pending computations."""

    def __init__(self, title: str, text: str = "", icon_name: str = "alert", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 28, 24, 28)
        lay.setSpacing(6)
        lay.setAlignment(Qt.AlignCenter)
        self._icon_name = icon_name
        self.icon = QLabel(alignment=Qt.AlignCenter)
        lay.addWidget(self.icon)
        self.title = label(title, "CardTitle")
        self.title.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.title)
        self.text = label(text, "Muted", wrap=True)
        self.text.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.text)
        self.actions = QHBoxLayout()
        self.actions.setAlignment(Qt.AlignCenter)
        lay.addLayout(self.actions)
        themes.changed.connect(self._paint)
        self._paint()

    def _paint(self, *_) -> None:
        self.icon.setPixmap(icons.pixmap(self._icon_name, themes.theme.text_faint, 32))

    def set(self, title: str, text: str = "") -> None:
        self.title.setText(title)
        self.text.setText(text)
