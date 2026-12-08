"""Read-only pandas DataFrame model for QTableView."""
from __future__ import annotations

from typing import Callable, Optional

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView


class DataFrameModel(QAbstractTableModel):
    def __init__(self, df: Optional[pd.DataFrame] = None, formatters: Optional[dict] = None,
                 colors: Optional[Callable] = None, bold_rows: Optional[set] = None,
                 tooltips: bool = True):
        super().__init__()
        self._df = df if df is not None else pd.DataFrame()
        self.formatters = formatters or {}
        self.colors = colors          # fn(row, col_name, value) -> hex | None
        self.bold_rows = bold_rows or set()
        self.tooltips = tooltips

    def set_frame(self, df: pd.DataFrame, bold_rows: Optional[set] = None) -> None:
        self.beginResetModel()
        self._df = df
        if bold_rows is not None:
            self.bold_rows = bold_rows
        self.endResetModel()

    @property
    def frame(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.columns)

    def _text(self, r: int, c: int) -> str:
        v = self._df.iat[r, c]
        col = self._df.columns[c]
        if col in self.formatters:
            try:
                return self.formatters[col](v)
            except Exception:
                pass
        if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
            return "—"
        if isinstance(v, pd.Timestamp):
            return v.strftime("%d %b %Y") if not pd.isna(v) else "—"
        if isinstance(v, float):
            return f"{v:,.4f}" if abs(v) < 10 else f"{v:,.1f}"
        return str(v)

    def data(self, index: QModelIndex, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        if role == Qt.DisplayRole:
            s = self._text(r, c)
            return s if len(s) < 220 else s[:217] + "…"
        if role == Qt.ToolTipRole and self.tooltips:
            s = self._text(r, c)
            return s if len(s) > 40 else None
        if role == Qt.ForegroundRole and self.colors:
            col = self._df.columns[c]
            hexc = self.colors(r, col, self._df.iat[r, c])
            return QColor(hexc) if hexc else None
        if role == Qt.FontRole and r in self.bold_rows:
            f = QFont()
            f.setBold(True)
            return f
        if role == Qt.TextAlignmentRole:
            v = self._df.iat[r, c]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(Qt.AlignRight | Qt.AlignVCenter)
            return int(Qt.AlignLeft | Qt.AlignVCenter)
        return None

    def headerData(self, section: int, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(section + 1)


def make_table(model: DataFrameModel, stretch_last: bool = True, row_height: int = 34,
               stretch_all: bool = False) -> QTableView:
    v = QTableView()
    v.setModel(model)
    v.setAlternatingRowColors(True)
    v.setSelectionBehavior(QAbstractItemView.SelectRows)
    v.setSelectionMode(QAbstractItemView.SingleSelection)
    v.setEditTriggers(QAbstractItemView.NoEditTriggers)
    v.verticalHeader().setVisible(False)
    v.verticalHeader().setDefaultSectionSize(row_height)
    v.setShowGrid(False)
    v.setWordWrap(False)
    v.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    v.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    h = v.horizontalHeader()
    h.setHighlightSections(False)
    h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    h.setStretchLastSection(stretch_last)
    h.setSectionResizeMode(QHeaderView.Stretch if stretch_all else QHeaderView.Interactive)
    return v
