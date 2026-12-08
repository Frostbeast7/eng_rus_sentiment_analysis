from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
                               QProgressBar, QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from ... import config
from ...core.preprocessing import PreprocessingUnavailable
from .. import icons, workers
from ..state import state
from ..theme import themes
from ..widgets import (Badge, Banner, Card, DataFrameModel, EmptyState, Segmented, label,
                       make_table)
from .base import BasePage


class PredictionPage(BasePage):
    title = "Sentiment Prediction"
    languages = None   # this page has its own explicit language control

    def build(self) -> None:
        self.history: list = []
        top = QHBoxLayout()
        top.setSpacing(18)

        # ---------------- input card
        inp = Card("Analyse a review", "The review is processed by the saved pipeline of the "
                                       "selected language. Text is never translated.")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(10)
        g.addWidget(label("Language", "KpiLabel"), 0, 0)
        self.lang = Segmented(list(config.LANGUAGES))
        self.lang.changed.connect(self._lang_changed)
        g.addWidget(self.lang, 0, 1, Qt.AlignLeft)
        g.addWidget(label("Model", "KpiLabel"), 1, 0)
        self.model = QComboBox()
        self.model.setMinimumWidth(300)
        self.model.currentIndexChanged.connect(lambda _i: self._model_note())
        g.addWidget(self.model, 1, 1, Qt.AlignLeft)
        g.setColumnStretch(1, 1)
        inp.body.addLayout(g)
        self.model_info = label("", "Faint", wrap=True)
        inp.body.addWidget(self.model_info)
        self.text = QPlainTextEdit()
        self.text.setMinimumHeight(190)
        self.text.textChanged.connect(self._count)
        inp.body.addWidget(self.text, 1)
        row = QHBoxLayout()
        self.chars = label("0 characters", "Faint")
        row.addWidget(self.chars)
        row.addStretch(1)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(lambda: self.text.clear())
        row.addWidget(self.clear_btn)
        self.predict_btn = QPushButton("  Predict Sentiment")
        self.predict_btn.setObjectName("Primary")
        self.predict_btn.setCursor(Qt.PointingHandCursor)
        self.predict_btn.clicked.connect(self._predict)
        row.addWidget(self.predict_btn)
        inp.body.addLayout(row)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedHeight(6)
        self.busy.hide()
        inp.body.addWidget(self.busy)
        self.busy_label = label("", "Muted")
        inp.body.addWidget(self.busy_label)
        top.addWidget(inp, 5)

        # ---------------- result card
        self.res_card = Card("Prediction result")
        self.res_stack = QStackedWidget()
        self.res_empty = EmptyState("No prediction yet",
                                    "Enter a review and press Predict Sentiment.", "predict")
        self.res_stack.addWidget(self.res_empty)
        self.res_view = QWidget()
        rv = QVBoxLayout(self.res_view)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(12)
        head = QHBoxLayout()
        self.res_icon = QLabel()
        head.addWidget(self.res_icon)
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(label("Predicted sentiment", "KpiLabel"))
        self.res_label = label("", "ResultLabel")
        col.addWidget(self.res_label)
        head.addLayout(col, 1)
        rv.addLayout(head)
        self.meta = QGridLayout()
        self.meta.setHorizontalSpacing(16)
        self.meta.setVerticalSpacing(6)
        self.meta_vals = {}
        for i, k in enumerate(["Language", "Model", "Timestamp", "Confidence"]):
            self.meta.addWidget(label(k, "Muted"), i, 0, Qt.AlignTop)
            v = label("", wrap=True)
            self.meta.addWidget(v, i, 1)
            self.meta_vals[k] = v
        self.meta.setColumnStretch(1, 1)
        rv.addLayout(self.meta)
        self.prob_box = QVBoxLayout()
        self.prob_box.setSpacing(6)
        rv.addLayout(self.prob_box)
        self.warn = Banner("", "warn")
        rv.addWidget(self.warn)
        rv.addWidget(label("Input review", "KpiLabel"))
        self.res_input = label("", "ReviewText", wrap=True, selectable=True)
        rv.addWidget(self.res_input)
        rv.addWidget(label("Preprocessed model input", "KpiLabel"))
        self.res_clean = label("", "ReviewText", wrap=True, selectable=True)
        rv.addWidget(self.res_clean)
        rv.addStretch(1)
        self.res_stack.addWidget(self.res_view)
        self.res_error = EmptyState("Prediction unavailable", "", "x")
        self.res_stack.addWidget(self.res_error)
        self.res_card.body.addWidget(self.res_stack)
        top.addWidget(self.res_card, 4)
        self.body.addLayout(top)

        # ---------------- history
        hist = Card("Prediction history", "Predictions made in this session (not saved to disk)")
        self.hist_model = DataFrameModel(colors=lambda r, c, v: themes.theme.sentiment(v)
                                         if c == "Prediction" else None)
        t = make_table(self.hist_model)
        t.setMinimumHeight(200)
        hist.body.addWidget(t)
        self.body.addWidget(hist)
        themes.changed.connect(self._repaint)
        self._lang_changed("English")

    # ------------------------------------------------------------------
    def on_data(self, b) -> None:
        self._lang_changed(self.lang.value())

    def _lang_changed(self, lang: str) -> None:
        b = state.bundle
        self.model.blockSignals(True)
        self.model.clear()
        best = b.best_model_key(lang) if b else None
        for k in config.MODEL_KEYS:
            text = config.MODEL_DISPLAY[k] + ("   ★ best macro F1" if k == best else "")
            self.model.addItem(text, k)
        if best:
            self.model.setCurrentIndex(list(config.MODEL_KEYS).index(best))
        self.model.blockSignals(False)
        self.text.setPlaceholderText(
            "e.g. The fabric feels cheap and the size runs small, but delivery was fast."
            if lang == "English" else
            "например: Ткань тонкая, размер маломерит, но доставка была быстрой.")
        self._model_note()

    def _model_note(self) -> None:
        lang, key = self.lang.value(), self.model.currentData()
        if key is None:
            return
        size = state.models.file_size_mb(lang, key)
        if size is None:
            self.model_info.setText(f"⚠ Model file {config.model_path(lang, key).name} not found.")
            self.predict_btn.setEnabled(False)
            return
        self.predict_btn.setEnabled(True)
        proba = "outputs class probabilities" if key != "svm" else \
            "does not output probabilities (decision scores are shown instead)"
        loaded = "loaded" if state.models.is_loaded(lang, key) else f"{size:,.0f} MB, loads on first use"
        warn = " Large file: first prediction may take up to a minute." if size > 100 else ""
        self.model_info.setText(f"{config.MODEL_DISPLAY[key]} {proba} · {loaded}.{warn}")

    def _count(self) -> None:
        n = len(self.text.toPlainText())
        self.chars.setText(f"{n:,} characters")

    # ------------------------------------------------------------------
    def _predict(self) -> None:
        lang, key = self.lang.value(), self.model.currentData()
        txt = self.text.toPlainText()
        if not txt.strip():
            self._error("Please enter a review to analyse.")
            return
        self.predict_btn.setEnabled(False)
        self.busy.show()
        self.busy_label.setText("Loading model and predicting…" if not state.models.is_loaded(lang, key)
                                else "Predicting…")
        workers.run(state.models.predict, lang, key, txt,
                    on_done=self._done, on_error=self._failed)

    def _finish(self) -> None:
        self.predict_btn.setEnabled(True)
        self.busy.hide()
        self.busy_label.setText("")
        self._model_note()

    def _failed(self, msg: str) -> None:
        self._finish()
        self._error(msg.split("\n\nTraceback")[0])

    def _error(self, msg: str) -> None:
        self.res_error.set("Prediction unavailable", msg)
        self.res_stack.setCurrentWidget(self.res_error)

    def _done(self, p) -> None:
        self._finish()
        self.last = p
        self.history.insert(0, {"Time": p.timestamp.strftime("%H:%M:%S"), "Language": p.language,
                                "Model": p.model_name, "Prediction": p.label,
                                "Confidence": (f"{p.probabilities[p.label]:.1%}"
                                               if p.probabilities else "n/a"),
                                "Review": p.text.replace("\n", " ")})
        self.hist_model.set_frame(pd.DataFrame(self.history))
        self._show(p)

    def _repaint(self, *_) -> None:
        if getattr(self, "last", None) is not None and self.res_stack.currentWidget() is self.res_view:
            self._show(self.last)

    def _show(self, p) -> None:
        from ..widgets import clear_layout
        t = themes.theme
        color = t.sentiment(p.label)
        self.res_icon.setPixmap(icons.pixmap(icons.SENTIMENT_ICON.get(p.label, "meh"), color, 44))
        self.res_label.setText(p.label)
        self.res_label.setStyleSheet(f"color:{color};")
        self.meta_vals["Language"].setText(p.language)
        self.meta_vals["Model"].setText(p.model_name)
        self.meta_vals["Timestamp"].setText(p.timestamp.strftime("%d %b %Y, %H:%M:%S"))
        clear_layout(self.prob_box)
        if p.probabilities:
            self.meta_vals["Confidence"].setText(
                f"{p.probabilities[p.label]:.1%} (predicted class probability)")
            rows = [(c, v, f"{v:.1%}") for c, v in p.probabilities.items()]
        else:
            self.meta_vals["Confidence"].setText(
                "Not available — Linear SVM does not estimate probabilities. Raw decision scores "
                "are shown below; higher means the class is favoured. They are not percentages.")
            lo = min(p.decision_scores.values())
            hi = max(p.decision_scores.values())
            span = (hi - lo) or 1
            rows = [(c, (v - lo) / span, f"{v:+.3f}") for c, v in p.decision_scores.items()]
        for c, frac, txt in sorted(rows, key=lambda r: config.SENTIMENTS.index(r[0])
                                   if r[0] in config.SENTIMENTS else 9):
            self.prob_box.addLayout(self._bar(c, frac, txt, c == p.label))
        if p.warnings:
            self.warn.set("<br>".join(p.warnings), "warn")
            self.warn.show()
        else:
            self.warn.hide()
        self.res_input.setText(p.text)
        self.res_clean.setText(p.cleaned)
        self.res_stack.setCurrentWidget(self.res_view)

    def _bar(self, cls, frac, txt, bold):
        t = themes.theme
        row = QHBoxLayout()
        name = label(cls)
        name.setFixedWidth(70)
        if bold:
            name.setStyleSheet("font-weight:600;")
        row.addWidget(name)
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        bar.setTextVisible(False)
        bar.setFixedHeight(10)
        bar.setStyleSheet(f"QProgressBar{{background:{t.surface_alt};border-radius:5px;}}"
                          f"QProgressBar::chunk{{background:{t.sentiment(cls)};border-radius:5px;}}")
        row.addWidget(bar, 1)
        v = label(txt)
        v.setFixedWidth(64)
        v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(v)
        return row
