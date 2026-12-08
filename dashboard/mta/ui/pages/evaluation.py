from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout

from ... import config
from ...core import insights
from .. import charts, icons
from ..state import state
from ..theme import themes
from ..widgets import (Badge, Banner, Card, ChartCard, DataFrameModel, EmptyState, InsightBox,
                       Segmented, label, make_table)
from .base import BasePage

_ORDER = list(config.MODEL_KEYS)
_SHORT = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic Reg.",
          "svm": "Linear SVM", "random_forest": "Random Forest"}


class EvaluationPage(BasePage):
    title = "Model Evaluation"
    languages = config.LANGUAGES

    def build(self) -> None:
        self.banner = Banner()
        self.body.addWidget(self.banner)

        best_row = QHBoxLayout()
        best_row.setSpacing(16)
        self.best_cards = {}
        for lang in config.LANGUAGES:
            c = Card()
            top = QHBoxLayout()
            ic = label()
            top.addWidget(ic)
            top.addWidget(label(f"Best {lang} model", "KpiLabel"), 1)
            badge = Badge("Selected by macro F1")
            top.addWidget(badge)
            c.body.addLayout(top)
            name = label("—", "KpiValue")
            c.body.addWidget(name)
            foot = label("", "KpiFoot", wrap=True)
            c.body.addWidget(foot)
            self.best_cards[lang] = (c, ic, name, foot)
            best_row.addWidget(c)
        self.body.addLayout(best_row)

        self.table_card = Card("Model comparison",
                               "Macro-averaged precision, recall and F1 on the hold-out set · "
                               "best model per language in bold")
        self.cmp_model = DataFrameModel()
        self.cmp_table = make_table(self.cmp_model)
        self.cmp_table.setMinimumHeight(320)
        self.table_card.body.addWidget(self.cmp_table)
        self.body.addWidget(self.table_card)

        self.c_acc = ChartCard("Accuracy comparison", "Hold-out accuracy by model and language", 280)
        self.c_f1 = ChartCard("Macro F1 comparison",
                              "Unweighted mean of per-class F1 — the selection criterion", 280)
        self.body.addLayout(self.row(self.c_acc, self.c_f1))
        self.c_pr = ChartCard("Precision and recall", "", 280)
        self.c_cls = ChartCard("Per-class F1 (language-wise evaluation)", "", 280)
        self.body.addLayout(self.row(self.c_pr, self.c_cls))
        self.rank_insight = InsightBox("Model ranking")
        self.body.addWidget(self.rank_insight)

        # ---- confusion matrix
        self.cm_card = Card("Confusion matrix",
                            "Rows: actual sentiment · columns: predicted sentiment · hold-out set")
        ctl = QHBoxLayout()
        ctl.addWidget(label("Model", "KpiLabel"))
        self.cm_model = QComboBox()
        for k in _ORDER:
            self.cm_model.addItem(config.MODEL_DISPLAY[k], k)
        self.cm_model.currentIndexChanged.connect(lambda _i: self._draw_cm())
        ctl.addWidget(self.cm_model)
        ctl.addSpacing(12)
        self.cm_mode = Segmented(["Counts", "Row %"])
        self.cm_mode.changed.connect(lambda _v: self._draw_cm())
        ctl.addWidget(self.cm_mode)
        ctl.addStretch(1)
        self.cm_lang = label("", "Muted")
        ctl.addWidget(self.cm_lang)
        self.cm_card.body.addLayout(ctl)
        inner = QHBoxLayout()
        inner.setSpacing(18)
        self.cm_chart = charts.Chart(height=340)
        inner.addWidget(self.cm_chart, 3)
        side = QVBoxLayout()
        side.addWidget(label("Per-class metrics", "CardTitle"))
        self.cls_model = DataFrameModel()
        self.cls_table = make_table(self.cls_model, stretch_all=True)
        self.cls_table.setMinimumHeight(170)
        side.addWidget(self.cls_table)
        self.cm_insight = InsightBox("Interpretation")
        side.addWidget(self.cm_insight)
        side.addStretch(1)
        inner.addLayout(side, 2)
        self.cm_card.body.addLayout(inner)
        self.body.addWidget(self.cm_card)

        # empty state shown when the evaluation cache does not exist
        self.cm_empty = EmptyState(
            "Confusion matrices have not been generated yet",
            "The project saved only aggregated metrics. The dashboard can reproduce the hold-out "
            "split (stratified 20%, random_state = 42) and run every saved model on it — no "
            "retraining. This loads all eight models, including the large Random Forest files, "
            "and takes a few minutes.", "chart")
        self.cm_build = QPushButton("Generate from saved models")
        self.cm_build.setObjectName("Primary")
        self.cm_build.clicked.connect(state.build_evaluation)
        self.cm_empty.actions.addWidget(self.cm_build)
        self.cm_progress = QProgressBar()
        self.cm_progress.setFixedWidth(360)
        self.cm_progress.hide()
        self.cm_empty_status = label("", "Muted")
        self.cm_empty.layout().addWidget(self.cm_progress, 0, Qt.AlignCenter)
        self.cm_empty.layout().addWidget(self.cm_empty_status, 0, Qt.AlignCenter)
        empty_card = Card()
        empty_card.body.addWidget(self.cm_empty)
        self.cm_empty_card = empty_card
        self.body.addWidget(empty_card)
        state.evaluation_progress.connect(self._eval_progress)
        state.evaluation_ready.connect(lambda _e: self.on_data(state.bundle))
        themes.changed.connect(self._paint_best)

    # ------------------------------------------------------------------
    def on_data(self, b) -> None:
        mc = b.model_comparison
        ev = b.evaluation or {}
        meta = ev.get("metadata", {})
        self._banner(b, meta)
        if mc is None:
            self.table_card.set_subtitle("results/model_comparison.csv was not found — "
                                         "no metrics can be shown.")
            self.cmp_model.set_frame(pd.DataFrame())
            for ch in (self.c_acc, self.c_f1, self.c_pr, self.c_cls):
                ch.set_renderer(lambda f, t, h: charts.message(f, t, "Model comparison file missing"))
        else:
            self._fill_table(b, mc)
            self._fill_charts(b, mc, ev)
        self._paint_best()
        if not getattr(self, "_cm_init", False):
            self._cm_init = True
            self._select_best_cm_model()
        has_cm = "confusion_matrices" in ev
        self.cm_card.setVisible(has_cm)
        self.cm_empty_card.setVisible(not has_cm)
        if has_cm:
            self._draw_cm()

    def on_language(self, lang: str) -> None:
        self._select_best_cm_model()
        self.on_data(state.bundle)

    def _select_best_cm_model(self) -> None:
        b = state.bundle
        key = self._best(b, self.language) if b is not None else None
        if key in _ORDER:
            self.cm_model.blockSignals(True)
            self.cm_model.setCurrentIndex(_ORDER.index(key))
            self.cm_model.blockSignals(False)

    def _banner(self, b, meta) -> None:
        lines = []
        langs = meta.get("languages", {})
        if langs:
            sizes = " · ".join(f"{l} n = {v['holdout_size']:,}" for l, v in langs.items()
                               if "holdout_size" in v)
            lines.append(f"<b>Evaluation set:</b> stratified 20% hold-out split "
                         f"(random_state = 42) — {sizes}. ")
        else:
            lines.append("<b>Evaluation set:</b> stratified 20% hold-out split (random_state = 42). ")
        lines.append("Models were selected by <b>macro F1 on this hold-out set</b>, so these figures "
                     "are <b>validation performance</b>. The project outputs contain no separate, "
                     "untouched final test set, so no final test performance is reported.")
        v = meta.get("verification")
        kind = "info"
        if v:
            if v.get("matches_stored_results"):
                lines.append(f"<br>✔ Re-running the saved models reproduces "
                             f"results/model_comparison.csv exactly (max difference "
                             f"{v['max_abs_diff']:.1e}).")
            else:
                kind = "warn"
                lines.append(f"<br>⚠ Re-computed metrics differ from model_comparison.csv "
                             f"(max difference {v.get('max_abs_diff')}). Confusion matrices may not "
                             f"correspond to the stored metrics.")
        self.banner.set("".join(lines), kind)

    def _best(self, b, lang):
        key = b.best_model_key(lang)
        if key is None and b.model_comparison is not None:
            d = b.model_comparison[b.model_comparison["Language"] == lang]
            if not d.empty:
                key = config.RESULT_NAME_TO_KEY.get(d.sort_values("Macro F1").iloc[-1]["Model"])
        return key

    def _paint_best(self, *_) -> None:
        b = state.bundle
        if b is None or b.model_comparison is None:
            return
        t = themes.theme
        mc = b.model_comparison
        for lang, (c, ic, name, foot) in self.best_cards.items():
            ic.setPixmap(icons.pixmap("trophy", t.language(lang), 20))
            key = self._best(b, lang)
            r = mc[(mc["Language"] == lang) & (mc["Model"] == config.MODEL_RESULT_NAME.get(key, ""))]
            if r.empty:
                name.setText("—")
                foot.setText("No results available")
                continue
            r = r.iloc[0]
            name.setText(config.MODEL_DISPLAY[key])
            foot.setText(f"Macro F1 {r['Macro F1']:.3f} · Accuracy {r['Accuracy']:.3f} · "
                         f"Precision {r['Macro Precision']:.3f} · Recall {r['Macro Recall']:.3f}")

    def _fill_table(self, b, mc) -> None:
        d = mc.copy()
        d["key"] = d["Model"].map(config.RESULT_NAME_TO_KEY)
        d["Model"] = d["key"].map(config.MODEL_DISPLAY)
        d = d.sort_values(["Language", "Macro F1"], ascending=[True, False]).reset_index(drop=True)
        bold = {i for i, r in d.iterrows() if r["key"] == self._best(b, r["Language"])}
        view = d[["Language", "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
                  "Weighted F1", "Training Time (seconds)", "Prediction Time (seconds)"]].copy()
        view.columns = ["Language", "Model", "Accuracy", "Precision", "Recall", "Macro F1",
                        "Weighted F1", "Train time (s)", "Predict time (s)"]
        view.insert(2, "Best", ["★ best" if i in bold else "" for i in range(len(view))])
        fmt = {c: (lambda x: f"{x:.4f}") for c in ("Accuracy", "Precision", "Recall", "Macro F1",
                                                    "Weighted F1")}
        fmt.update({"Train time (s)": lambda x: f"{x:,.1f}", "Predict time (s)": lambda x: f"{x:.2f}"})
        self.cmp_model.formatters = fmt
        self.cmp_model.set_frame(view, bold_rows=bold)
        h = self.cmp_table.horizontalHeader()
        for i, w in enumerate([90, 190, 70, 90, 90, 90, 90, 100, 110, 120]):
            if i < view.shape[1]:
                h.resizeSection(i, w)

    def _fill_charts(self, b, mc, ev) -> None:
        langs = [l for l in config.LANGUAGES if (mc["Language"] == l).any()]

        def val(lang, key, metric):
            r = mc[(mc["Language"] == lang) & (mc["Model"] == config.MODEL_RESULT_NAME[key])]
            return float(r.iloc[0][metric]) if not r.empty else 0.0

        cats = [_SHORT[k] for k in _ORDER]

        def metric_chart(metric):
            def r(fig, t, hv):
                ax = fig.add_subplot(111)
                series = [(l, [val(l, k, metric) for k in _ORDER], t.language(l)) for l in langs]
                charts.grouped_bars(ax, t, hv, cats, series, fmt=lambda v: f"{v:.3f}",
                                    ylim=(0, 1.08), legend_loc="upper right")
                ax.yaxis.set_major_formatter(charts.FuncFormatter(lambda v, p: f"{v:.1f}"))
                ax.tick_params(axis="x", labelsize=8)
            return r
        self.c_acc.set_renderer(metric_chart("Accuracy"))
        self.c_f1.set_renderer(metric_chart("Macro F1"))

        lang = self.language
        self.c_pr.set_subtitle(f"{lang} · macro-averaged over the three classes")

        def r_pr(fig, t, hv):
            ax = fig.add_subplot(111)
            series = [("Precision", [val(lang, k, "Macro Precision") for k in _ORDER], t.metric_a),
                      ("Recall", [val(lang, k, "Macro Recall") for k in _ORDER], t.metric_b)]
            charts.grouped_bars(ax, t, hv, cats, series, fmt=lambda v: f"{v:.3f}", ylim=(0, 1.08))
            ax.yaxis.set_major_formatter(charts.FuncFormatter(lambda v, p: f"{v:.1f}"))
            ax.tick_params(axis="x", labelsize=8)
        self.c_pr.set_renderer(r_pr)

        pc = ev.get("per_class_metrics")
        self.c_cls.set_subtitle(f"{lang} · F1 for each sentiment class, all four models")

        def r_cls(fig, t, hv):
            if pc is None:
                charts.message(fig, t, "Per-class results require the evaluation cache\n"
                                       "(generate it in the confusion matrix section below)")
                return
            ax = fig.add_subplot(111)
            d = pc[pc["language"] == lang]
            series = []
            for k in _ORDER:
                dk = d[d["model"] == k].set_index("class").reindex(config.SENTIMENTS)
                series.append((_SHORT[k], list(dk["f1"].fillna(0)), t.model(k)))
            charts.grouped_bars(ax, t, hv, list(config.SENTIMENTS), series,
                                fmt=lambda v: f"{v:.2f}", label_values=False, ylim=(0, 1.15),
                                legend_loc="upper center")
            ax.yaxis.set_major_formatter(charts.FuncFormatter(lambda v, p: f"{v:.1f}"))
        self.c_cls.set_renderer(r_cls)
        self.rank_insight.set_text(" ".join(insights.model_ranking_text(mc, l) for l in langs))

    # ------------------------------------------------------------------
    def _draw_cm(self) -> None:
        b = state.bundle
        ev = b.evaluation or {}
        cmdf = ev.get("confusion_matrices")
        if cmdf is None:
            return
        key = self.cm_model.currentData()
        lang = self.language
        best = self._best(b, lang)
        self.cm_lang.setText(f"Language: <b>{lang}</b> (top bar)"
                             + (" · this is the selected best model" if key == best else ""))
        d = cmdf[(cmdf["language"] == lang) & (cmdf["model"] == key)]
        if d.empty:
            self.cm_chart.set_renderer(lambda f, t, h: charts.message(
                f, t, f"No confusion matrix for {lang} {config.MODEL_DISPLAY[key]}"))
            self.cm_insight.set_text("")
            self.cls_model.set_frame(pd.DataFrame())
            return
        cm = d.pivot(index="actual", columns="predicted", values="count").reindex(
            index=config.SENTIMENTS, columns=config.SENTIMENTS).fillna(0).astype(int)
        mat = cm.values.astype(float)
        row_tot = mat.sum(axis=1, keepdims=True)
        row_pct = np.divide(mat, row_tot, out=np.zeros_like(mat), where=row_tot > 0)
        pct_mode = self.cm_mode.value() == "Row %"
        shown = row_pct if pct_mode else mat
        annot = np.empty(mat.shape, dtype=object)
        for i in range(3):
            for j in range(3):
                annot[i, j] = (f"{row_pct[i, j]:.1%}\n({int(mat[i, j]):,})" if pct_mode
                               else f"{int(mat[i, j]):,}\n({row_pct[i, j]:.1%})")
        labels = list(config.SENTIMENTS)

        def tip(i, j):
            kind = "Correct" if i == j else "Error"
            return (f"{kind}: actual {labels[i]} → predicted {labels[j]}\n"
                    f"{int(mat[i, j]):,} reviews · {row_pct[i, j]:.1%} of actual {labels[i]}")

        def r(fig, t, hv):
            ax = fig.add_subplot(111)
            charts.heatmap(ax, t, hv, shown, labels, labels, annot,
                           xlabel="Predicted sentiment", ylabel="Actual sentiment", tip=tip)
        self.cm_chart.set_renderer(r)
        self.cm_insight.set_text(insights.confusion_text(cm))
        pc = ev.get("per_class_metrics")
        if pc is not None:
            p = pc[(pc["language"] == lang) & (pc["model"] == key)][
                ["class", "precision", "recall", "f1", "support"]].copy()
            p.columns = ["Class", "Precision", "Recall", "F1", "Support"]
            self.cls_model.formatters = {c: (lambda x: f"{x:.3f}") for c in ("Precision", "Recall", "F1")}
            self.cls_model.formatters["Support"] = lambda x: f"{int(x):,}"
            self.cls_model.set_frame(p.reset_index(drop=True))

    def _eval_progress(self, p: int, msg: str) -> None:
        if p < 0:
            self.cm_progress.hide()
            self.cm_build.setEnabled(True)
            self.cm_empty_status.setText("Failed: " + msg.splitlines()[0])
            return
        self.cm_build.setEnabled(False)
        self.cm_progress.show()
        self.cm_progress.setValue(p)
        self.cm_empty_status.setText(msg)
