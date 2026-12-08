"""Light / dark theme tokens, Qt stylesheet and a global theme manager."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QPalette


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    surface: str          # cards
    surface_alt: str      # inputs, table header, hover
    border: str
    text: str
    text_muted: str
    text_faint: str
    sidebar: str
    sidebar_hover: str
    sidebar_text: str
    sidebar_active_bg: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent2: str
    success: str
    warning: str
    error: str
    grid: str
    # data-viz roles (validated: see README "Colour palette")
    lang_en: str
    lang_ru: str
    sent_neg: str
    sent_neu: str
    sent_pos: str
    metric_a: str
    metric_b: str
    models: tuple         # categorical slots for the four classifiers
    seq: tuple            # sequential ramp for heatmaps (light -> dark)

    @property
    def is_dark(self) -> bool:
        return self.name == "dark"

    def sentiment(self, s: str) -> str:
        return {"Negative": self.sent_neg, "Neutral": self.sent_neu,
                "Positive": self.sent_pos}.get(s, self.text_muted)

    def language(self, lang: str) -> str:
        return self.lang_en if lang == "English" else self.lang_ru

    def model(self, key: str) -> str:
        order = ("naive_bayes", "logistic_regression", "svm", "random_forest")
        return self.models[order.index(key)] if key in order else self.text_muted


LIGHT = Theme(
    name="light", bg="#F5F7FB", surface="#FFFFFF", surface_alt="#F3F4F8",
    border="#E5E7EB", text="#1F2937", text_muted="#6B7280", text_faint="#9CA3AF",
    sidebar="#111827", sidebar_hover="#1F2937", sidebar_text="#9CA3AF",
    sidebar_active_bg="#272F64",
    accent="#4F46E5", accent_hover="#4338CA", accent_soft="#EEF2FF", accent2="#0EA5E9",
    success="#16A34A", warning="#F59E0B", error="#DC2626", grid="#EEF0F4",
    lang_en="#4F46E5", lang_ru="#F47230",
    sent_neg="#DC2626", sent_neu="#9CA3AF", sent_pos="#2563EB",
    metric_a="#257DE0", metric_b="#00B894",
    models=("#257DE0", "#00B894", "#6A4CE2", "#F2A600"),
    seq=("#F5F8FF", "#CCE3FD", "#84B9F3", "#338CED", "#1B64BE", "#0E3D7E"),
)

DARK = Theme(
    name="dark", bg="#0B1020", surface="#151B2E", surface_alt="#1C2438",
    border="#273049", text="#E5E7EB", text_muted="#9CA3AF", text_faint="#6B7280",
    sidebar="#070B16", sidebar_hover="#141A2C", sidebar_text="#8B93A7",
    sidebar_active_bg="#232A5C",
    accent="#818CF8", accent_hover="#A5B4FC", accent_soft="#232A5C", accent2="#38BDF8",
    success="#22C55E", warning="#FBBF24", error="#F87171", grid="#222A40",
    lang_en="#818CF8", lang_ru="#E76624",
    sent_neg="#F05252", sent_neu="#9CA3AF", sent_pos="#4C8DF6",
    metric_a="#338CED", metric_b="#00A888",
    models=("#338CED", "#00A888", "#9887EF", "#D28E05"),
    seq=("#1A2238", "#1757AC", "#1B64BE", "#338CED", "#84B9F3", "#CCE3FD"),
)

FONT_FAMILY = "Segoe UI"


def stylesheet(t: Theme) -> str:
    return f"""
* {{ font-family: '{FONT_FAMILY}'; font-size: 10pt; color: {t.text}; }}
QMainWindow, #Workspace {{ background: {t.bg}; }}
QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border};
            padding: 6px 8px; border-radius: 6px; }}

/* ---------- sidebar ---------- */
#Sidebar {{ background: {t.sidebar}; border: none; }}
#Sidebar QLabel {{ color: {t.sidebar_text}; }}
#BrandTitle {{ color: #FFFFFF; font-size: 11pt; font-weight: 600; }}
#BrandSub {{ color: {t.sidebar_text}; font-size: 8.5pt; }}
#NavSection {{ color: #6B7280; font-size: 8pt; font-weight: 600; letter-spacing: 1px; padding-left: 14px; }}
#NavButton {{ background: transparent; color: {t.sidebar_text}; border: none; border-radius: 8px;
              text-align: left; padding: 9px 12px; font-size: 10pt; }}
#NavButton:hover {{ background: {t.sidebar_hover}; color: #E5E7EB; }}
#NavButton:checked {{ background: {t.sidebar_active_bg}; color: #FFFFFF; font-weight: 600; }}
#SidebarFooter {{ color: #6B7280; font-size: 8.5pt; }}

/* ---------- header ---------- */
#Header {{ background: {t.surface}; border-bottom: 1px solid {t.border}; }}
#HeaderEyebrow {{ color: {t.text_muted}; font-size: 8.5pt; }}
#HeaderTitle {{ font-size: 14pt; font-weight: 600; }}
#StatusPill {{ background: {t.surface_alt}; border: 1px solid {t.border}; border-radius: 13px; }}
#StatusPill QLabel {{ font-size: 9pt; color: {t.text_muted}; }}

/* ---------- cards & text ---------- */
#Card {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 12px; }}
#CardTitle {{ font-size: 11pt; font-weight: 600; }}
#CardSubtitle {{ color: {t.text_muted}; font-size: 9pt; }}
#KpiLabel {{ color: {t.text_muted}; font-size: 9pt; font-weight: 500; }}
#KpiValue {{ font-size: 20pt; font-weight: 600; }}
#KpiFoot {{ color: {t.text_muted}; font-size: 8.5pt; }}
#Muted {{ color: {t.text_muted}; }}
#Faint {{ color: {t.text_faint}; font-size: 8.5pt; }}
#SectionTitle {{ font-size: 12pt; font-weight: 600; }}
#SectionSub {{ color: {t.text_muted}; }}
#Insight {{ background: {t.accent_soft}; border: 1px solid {t.border}; border-left: 3px solid {t.accent};
            border-radius: 8px; }}
#InsightTitle {{ color: {t.accent}; font-weight: 600; font-size: 9pt; }}
#Banner {{ background: {t.surface_alt}; border: 1px solid {t.border}; border-radius: 8px; }}
#BannerWarn {{ background: {'#3A2A0C' if t.is_dark else '#FFFBEB'}; border: 1px solid {t.warning};
               border-radius: 8px; }}
#BannerError {{ background: {'#3A1414' if t.is_dark else '#FEF2F2'}; border: 1px solid {t.error};
                border-radius: 8px; }}
#Badge {{ border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; font-weight: 600; }}
#BigScore {{ font-size: 30pt; font-weight: 600; }}
#ResultLabel {{ font-size: 22pt; font-weight: 700; }}
#ReviewText {{ background: {t.surface_alt}; border: 1px solid {t.border}; border-radius: 8px; padding: 8px; }}

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTextEdit {{
    background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px; padding: 6px 10px;
    selection-background-color: {t.accent}; selection-color: #FFFFFF; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus {{ border: 1px solid {t.accent}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {t.surface}; border: 1px solid {t.border};
    selection-background-color: {t.accent_soft}; selection-color: {t.text}; outline: 0; padding: 4px; }}
QComboBox:disabled, QLineEdit:disabled {{ color: {t.text_faint}; background: {t.surface_alt}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; border: none; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {t.border};
                        background: {t.surface}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border: 1px solid {t.accent}; }}

QPushButton {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px;
               padding: 7px 14px; font-weight: 500; }}
QPushButton:hover {{ background: {t.surface_alt}; }}
QPushButton:disabled {{ color: {t.text_faint}; }}
QPushButton#Primary {{ background: {t.accent}; border: 1px solid {t.accent}; color: #FFFFFF; }}
QPushButton#Primary:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton#Primary:disabled {{ background: {t.border}; border-color: {t.border}; color: {t.text_faint}; }}
QPushButton#IconButton {{ padding: 6px; border-radius: 8px; }}
QPushButton#Segment {{ border-radius: 0; padding: 6px 14px; background: {t.surface}; }}
QPushButton#Segment:checked {{ background: {t.accent}; color: #FFFFFF; border-color: {t.accent}; }}
QPushButton#SegmentFirst {{ border-top-right-radius: 0; border-bottom-right-radius: 0; padding: 6px 14px; }}
QPushButton#SegmentLast {{ border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 6px 14px; }}
QPushButton#SegmentFirst:checked, QPushButton#SegmentLast:checked {{
    background: {t.accent}; color: #FFFFFF; border-color: {t.accent}; }}
QPushButton#Link {{ border: none; background: transparent; color: {t.accent}; padding: 2px 4px; }}

/* ---------- tabs ---------- */
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {t.text_muted}; padding: 8px 16px; margin-right: 4px;
                border: none; border-bottom: 2px solid transparent; font-weight: 500; }}
QTabBar::tab:selected {{ color: {t.accent}; border-bottom: 2px solid {t.accent}; }}
QTabBar::tab:hover {{ color: {t.text}; }}

/* ---------- tables ---------- */
QTableView {{ background: {t.surface}; alternate-background-color: {t.surface_alt};
              border: 1px solid {t.border}; border-radius: 8px; gridline-color: transparent;
              selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
QTableView::item {{ padding: 4px 8px; border: none; }}
QHeaderView::section {{ background: {t.surface_alt}; color: {t.text_muted}; border: none;
    border-bottom: 1px solid {t.border}; padding: 8px; font-weight: 600; font-size: 9pt; }}
QTableCornerButton::section {{ background: {t.surface_alt}; border: none; }}

/* ---------- misc ---------- */
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t.border}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {t.text_faint}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t.border}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QProgressBar {{ background: {t.surface_alt}; border: none; border-radius: 4px; height: 8px;
                text-align: center; font-size: 8pt; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 4px; }}
QMessageBox, QDialog {{ background: {t.surface}; }}
QSplitter::handle {{ background: {t.border}; }}
"""


class ThemeManager(QObject):
    changed = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.theme: Theme = LIGHT

    def toggle(self) -> None:
        self.set(DARK if self.theme is LIGHT else LIGHT)

    def set(self, theme: Theme) -> None:
        self.theme = theme
        self.changed.emit(theme)

    def apply(self, app) -> None:
        t = self.theme
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(t.bg))
        pal.setColor(QPalette.Base, QColor(t.surface))
        pal.setColor(QPalette.AlternateBase, QColor(t.surface_alt))
        pal.setColor(QPalette.Text, QColor(t.text))
        pal.setColor(QPalette.WindowText, QColor(t.text))
        pal.setColor(QPalette.Button, QColor(t.surface))
        pal.setColor(QPalette.ButtonText, QColor(t.text))
        pal.setColor(QPalette.Highlight, QColor(t.accent))
        pal.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
        pal.setColor(QPalette.ToolTipBase, QColor(t.surface))
        pal.setColor(QPalette.ToolTipText, QColor(t.text))
        pal.setColor(QPalette.PlaceholderText, QColor(t.text_faint))
        app.setPalette(pal)
        app.setStyleSheet(stylesheet(t))


themes = ThemeManager()
