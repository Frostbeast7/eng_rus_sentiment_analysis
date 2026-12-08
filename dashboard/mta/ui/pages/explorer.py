from __future__ import annotations

import html
import math

import pandas as pd
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QHeaderView, QLineEdit, QMessageBox, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

from ... import config
from .. import icons
from ..theme import themes
from ..widgets import Badge, Card, DataFrameModel, label, make_table
from .base import BasePage

_COLUMNS = [("doc_index", "Doc #"), ("language", "Language"), ("sentiment", "Sentiment"),
            ("rating", "Rating"), ("review_date_parsed", "Date"), ("product_id", "Product"),
            ("review_title", "Title"), ("review_text", "Review")]
_EXPORT_DROP = {"doc_index", "review_date_parsed", "word_count", "char_count"}


class ExplorerPage(BasePage):
    title = "Dataset Explorer"
    languages = ("All languages", "English", "Russian")

    def build(self) -> None:
        self.page = 0
        self.filtered = pd.DataFrame()
        # ---- dataset information panel
        self.info_cards = {}
        info_row = QHBoxLayout()
        info_row.setSpacing(16)
        for lang in config.LANGUAGES:
            c = Card(f"{lang} dataset", config.DATASET_SOURCE[lang])
            g = QGridLayout()
            g.setHorizontalSpacing(18)
            g.setVerticalSpacing(4)
            c.body.addLayout(g)
            c.grid_info = g
            self.info_cards[lang] = c
            info_row.addWidget(c)
        self.body.addLayout(info_row)

        # ---- filters + table
        card = Card()
        f = QHBoxLayout()
        f.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search review text or title…")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(280)
        self.search_action = self.search.addAction(icons.icon("search", themes.theme.text_muted),
                                                   QLineEdit.LeadingPosition)
        f.addWidget(self.search, 2)
        self.sent = QComboBox()
        self.sent.addItems(["All sentiments", *config.SENTIMENTS])
        f.addWidget(self.sent)
        self.rating = QComboBox()
        self.rating.addItems(["All ratings", "5 ★", "4 ★", "3 ★", "2 ★", "1 ★"])
        self.rating.setToolTip("Star ratings exist only in the English dataset")
        f.addWidget(self.rating)
        self.count = label("", "Muted")
        f.addWidget(self.count, 1, Qt.AlignRight)
        self.export = QPushButton(" Export CSV")
        self.export.setIconSize(QSize(16, 16))
        self.export.clicked.connect(self._export)
        f.addWidget(self.export)
        card.body.addLayout(f)

        self.model = DataFrameModel(colors=self._color)
        self.table = make_table(self.model)
        self.table.setMinimumHeight(430)
        self.table.doubleClicked.connect(self._open_detail)
        card.body.addWidget(self.table, 1)

        pager = QHBoxLayout()
        pager.addWidget(label("Double-click a row to read the full review.", "Faint"))
        pager.addStretch(1)
        self.page_size = QComboBox()
        self.page_size.addItems(["25", "50", "100", "200"])
        self.page_size.setCurrentText("50")
        pager.addWidget(label("Rows per page", "Muted"))
        pager.addWidget(self.page_size)
        self.prev = QPushButton()
        self.prev.setObjectName("IconButton")
        self.next = QPushButton()
        self.next.setObjectName("IconButton")
        self.page_label = label("", "Muted")
        pager.addSpacing(12)
        pager.addWidget(self.prev)
        pager.addWidget(self.page_label)
        pager.addWidget(self.next)
        card.body.addLayout(pager)
        self.body.addWidget(card, 1)

        self._debounce = QTimer(self, singleShot=True, interval=300)
        self._debounce.timeout.connect(self.apply_filters)
        self.search.textChanged.connect(lambda _t: self._debounce.start())
        self.sent.currentIndexChanged.connect(lambda _i: self.apply_filters())
        self.rating.currentIndexChanged.connect(lambda _i: self.apply_filters())
        self.page_size.currentIndexChanged.connect(lambda _i: self._goto(0))
        self.prev.clicked.connect(lambda: self._goto(self.page - 1))
        self.next.clicked.connect(lambda: self._goto(self.page + 1))
        themes.changed.connect(self._paint)
        self._paint()

    def _paint(self, *_) -> None:
        t = themes.theme
        self.prev.setIcon(icons.icon("chevron_left", t.text, 16))
        self.next.setIcon(icons.icon("chevron_right", t.text, 16))
        self.export.setIcon(icons.icon("download", t.text, 16))
        self.search_action.setIcon(icons.icon("search", t.text_muted))
        self.model.layoutChanged.emit()

    def _color(self, _r, col, val):
        if col == "Sentiment":
            return themes.theme.sentiment(val)
        return None

    # ------------------------------------------------------------------
    def on_data(self, b) -> None:
        self._fill_info(b)
        self.apply_filters()

    def on_language(self, lang: str) -> None:
        self.apply_filters()

    def _fill_info(self, b) -> None:
        from ..widgets import clear_layout
        for lang, card in self.info_cards.items():
            g = card.grid_info
            clear_layout(g)
            df = b.datasets.get(lang)
            q = b.quality.get(lang, {})
            if df is None:
                g.addWidget(label("Dataset file not found:\n" + str(config.CLEANED_FILES[lang]),
                                  "Muted", wrap=True), 0, 0)
                continue
            cols = [c for c in df.columns if c not in
                    ("doc_index", "review_date_parsed", "word_count", "char_count")]
            miss = q.get("cleaned_missing", {})
            empty = [c for c in cols if miss.get(c, 0) == len(df)]
            cols = [c for c in cols if c not in empty]
            miss_txt = ", ".join(f"{c} {v:,}" for c, v in miss.items()
                                 if v and c in cols) or "None"
            if empty:
                miss_txt += f"  ·  not provided by this source: {', '.join(empty)}"
            rows = [
                ("Source", q.get("raw_file", config.CLEANED_FILES[lang].name)),
                ("Language", lang),
                ("Records", f"{len(df):,} cleaned" + (f"  (raw {q['raw_rows']:,})" if q.get("raw_rows") else "")),
                ("Columns", ", ".join(cols)),
                ("Missing values", miss_txt),
                ("Duplicates", (f"{q['duplicates_removed']:,} removed during cleaning; "
                                if "duplicates_removed" in q else "")
                 + f"{q.get('cleaned_duplicate_text', 0):,} remaining"),
            ]
            for i, (k, v) in enumerate(rows):
                g.addWidget(label(k, "Muted"), i, 0, Qt.AlignTop)
                g.addWidget(label(str(v), wrap=True, selectable=True), i, 1)
            g.setColumnStretch(1, 1)

    # ------------------------------------------------------------------
    def apply_filters(self) -> None:
        b = self._bundle()
        if b is None:
            return
        df = b.combined
        if self.language in config.LANGUAGES:
            df = df[df["language"] == self.language]
        if self.sent.currentIndex() > 0:
            df = df[df["sentiment"] == self.sent.currentText()]
        has_rating = "rating" in df.columns and df["rating"].notna().any()
        self.rating.setEnabled(has_rating)
        if self.rating.currentIndex() > 0 and "rating" in df.columns:
            df = df[df["rating"] == float(self.rating.currentText()[0])]
        q = self.search.text().strip()
        if q:
            m = df["review_text"].str.contains(q, case=False, regex=False, na=False)
            if "review_title" in df.columns:
                m |= df["review_title"].astype("string").str.contains(q, case=False, regex=False,
                                                                      na=False)
            df = df[m]
        self.filtered = df
        self._goto(0)

    def _goto(self, page: int) -> None:
        size = int(self.page_size.currentText())
        n = len(self.filtered)
        pages = max(1, math.ceil(n / size))
        self.page = max(0, min(page, pages - 1))
        chunk = self.filtered.iloc[self.page * size:(self.page + 1) * size]
        cols = [(c, h) for c, h in _COLUMNS if c in chunk.columns]
        view = chunk[[c for c, _ in cols]].copy()
        view.columns = [h for _, h in cols]
        if "Doc #" in view:
            view["Doc #"] = view["Doc #"] + 1
        for c in ("Title", "Review"):
            if c in view:
                view[c] = view[c].map(lambda v: html.unescape(v) if isinstance(v, str) else v)
        if "Rating" in view:
            view["Rating"] = view["Rating"].map(lambda v: "—" if pd.isna(v) else f"{int(v)} ★")
        self.model.set_frame(view.reset_index(drop=True))
        self._size_columns(view)
        total = sum(len(d) for d in self._bundle().datasets.values() if d is not None)
        self.count.setText(f"<b>{n:,}</b> of {total:,} reviews")
        self.page_label.setText(f"Page {self.page + 1:,} of {pages:,}")
        self.prev.setEnabled(self.page > 0)
        self.next.setEnabled(self.page < pages - 1)
        self.export.setEnabled(n > 0)

    def _size_columns(self, view: pd.DataFrame) -> None:
        widths = {"Doc #": 70, "Language": 90, "Sentiment": 95, "Rating": 70, "Date": 105,
                  "Product": 110, "Title": 200}
        h = self.table.horizontalHeader()
        for i, c in enumerate(view.columns):
            if c in widths:
                h.resizeSection(i, widths[c])
        h.setSectionResizeMode(len(view.columns) - 1, QHeaderView.Stretch)

    def _bundle(self):
        from ..state import state
        return state.bundle

    # ------------------------------------------------------------------
    def _export(self) -> None:
        if self.filtered.empty:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export filtered reviews",
                                              "filtered_reviews.csv", "CSV files (*.csv)")
        if not path:
            return
        out = self.filtered[[c for c in self.filtered.columns if c not in _EXPORT_DROP]]
        try:
            out.to_csv(path, index=False, encoding="utf-8-sig")
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QMessageBox.information(self, "Export complete", f"Saved {len(out):,} reviews to\n{path}")

    def _open_detail(self, index) -> None:
        size = int(self.page_size.currentText())
        row = self.filtered.iloc[self.page * size + index.row()]
        d = QDialog(self)
        d.setWindowTitle(f"{row['language']} review #{row['doc_index'] + 1}")
        d.resize(680, 520)
        lay = QVBoxLayout(d)
        lay.setContentsMargins(20, 18, 20, 16)
        top = QHBoxLayout()
        top.addWidget(Badge(row["language"], themes.theme.language(row["language"])))
        top.addWidget(Badge(row["sentiment"], themes.theme.sentiment(row["sentiment"])))
        if pd.notna(row.get("rating")):
            top.addWidget(Badge(f"{int(row['rating'])} ★", themes.theme.warning))
        top.addStretch(1)
        meta = []
        if pd.notna(row.get("review_date_parsed")):
            meta.append(row["review_date_parsed"].strftime("%d %b %Y"))
        if pd.notna(row.get("product_id")):
            meta.append(f"Product {row['product_id']}")
        top.addWidget(label(" · ".join(meta), "Muted"))
        lay.addLayout(top)
        if pd.notna(row.get("review_title")):
            lay.addWidget(label(str(row["review_title"]), "CardTitle", wrap=True))
        lay.addWidget(label("Review text", "KpiLabel"))
        t1 = QPlainTextEdit(html.unescape(row["review_text"]), readOnly=True)
        lay.addWidget(t1, 2)
        lay.addWidget(label("Preprocessed text (model input)", "KpiLabel"))
        t2 = QPlainTextEdit(row["cleaned_text"], readOnly=True)
        lay.addWidget(t2, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        d.exec()
