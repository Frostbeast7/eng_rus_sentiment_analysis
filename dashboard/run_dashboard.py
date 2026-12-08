"""Launch the Multilingual Text Analytics dashboard.

    python run_dashboard.py            # light theme
    python run_dashboard.py --dark     # start in dark theme
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("Multilingual Text Analytics")
    app.setFont(QFont("Segoe UI", 10))

    from mta.ui import icons
    from mta.ui.main_window import MainWindow
    from mta.ui.state import state
    from mta.ui.theme import DARK, themes

    if "--dark" in sys.argv:
        themes.theme = DARK
    themes.apply(app)
    app.setWindowIcon(icons.icon("logo", themes.theme.accent, 64))
    win = MainWindow()
    win.show()
    state.refresh()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
