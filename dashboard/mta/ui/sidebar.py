from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .. import __version__
from . import icons
from .theme import themes
from .widgets import label

NAV = [
    ("overview", "Overview", "overview"),
    ("explorer", "Dataset Explorer", "database"),
    ("text", "Text Analytics", "text"),
    ("sentiment", "Sentiment Analysis", "sentiment"),
    ("evaluation", "Model Evaluation", "chart"),
    ("prediction", "Sentiment Prediction", "predict"),
    ("results", "Results & Discussion", "results"),
    ("about", "About Project", "about"),
]
_SECTIONS = {"overview": "ANALYTICS", "evaluation": "MODELLING", "results": "REPORT"}


class Sidebar(QFrame):
    navigate = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(244)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(2)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        self.logo = QLabel()
        self.logo.setFixedSize(36, 36)
        self.logo.setAlignment(Qt.AlignCenter)
        brand.addWidget(self.logo)
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(label("Text Analytics", "BrandTitle"))
        col.addWidget(label("English · Russian reviews", "BrandSub"))
        brand.addLayout(col, 1)
        lay.addLayout(brand)
        lay.addSpacing(22)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict = {}
        for key, text, icon_name in NAV:
            if key in _SECTIONS:
                if key != "overview":
                    lay.addSpacing(14)
                lay.addWidget(label(_SECTIONS[key], "NavSection"))
                lay.addSpacing(4)
            b = QPushButton("  " + text.replace("&", "&&"))
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setIconSize(QSize(18, 18))
            b.setProperty("icon_name", icon_name)
            b.clicked.connect(lambda _c=False, k=key: self.navigate.emit(k))
            b.toggled.connect(lambda _c, btn=b: self._paint(btn))
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b)
        lay.addStretch(1)
        foot = QFrame()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(6, 10, 6, 0)
        fl.setSpacing(2)
        self.offline = label("●  Offline · all data local", "SidebarFooter")
        fl.addWidget(self.offline)
        fl.addWidget(label(f"Version {__version__}", "SidebarFooter"))
        lay.addWidget(foot)
        themes.changed.connect(self._paint_all)
        self._paint_all()

    def _paint(self, b: QPushButton) -> None:
        color = "#FFFFFF" if b.isChecked() else themes.theme.sidebar_text
        b.setIcon(icons.icon(b.property("icon_name"), color, 18))

    def _paint_all(self, *_) -> None:
        t = themes.theme
        for b in self.buttons.values():
            self._paint(b)
        self.logo.setStyleSheet(f"background:{t.accent}; border-radius:9px;")
        self.logo.setPixmap(icons.pixmap("logo", "#FFFFFF", 20, 2.4))
        self.offline.setStyleSheet(f"color:{t.success}; font-size:8.5pt;")

    def select(self, key: str) -> None:
        self.buttons[key].setChecked(True)
