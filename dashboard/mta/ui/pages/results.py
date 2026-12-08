from __future__ import annotations

import html

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout

from ... import config
from ...core import insights
from ...core.insights import num, pct
from ..state import state
from ..theme import themes
from ..widgets import Badge, Card, DataFrameModel, InsightBox, clear_layout, label, make_table
from .base import BasePage


def _ul(items) -> str:
    return "<ul style='margin-left:-20px; margin-top:2px'>" + "".join(
        f"<li style='margin-bottom:5px'>{i}</li>" for i in items) + "</ul>"


class ResultsPage(BasePage):
    title = "Results & Discussion"

    def build(self) -> None:
        self.key = Card("Key Findings", "Generated automatically from the loaded datasets, "
                                        "cached analytics and evaluation outputs")
        self.key_text = label("", wrap=True, selectable=True)
        self.key_text.setTextFormat(Qt.RichText)
        self.key.body.addWidget(self.key_text)
        self.body.addWidget(self.key)

        self.sections = {}
        names = [("dataset", "Dataset summary"), ("patterns", "Language-wise sentiment patterns"),
                 ("words", "Important frequent words"), ("tfidf", "TF-IDF findings"),
                 ("similarity", "Document similarity findings"),
                 ("best", "Best-performing model for each language"),
                 ("errors", "Classification errors")]
        cards = []
        for k, title in names:
            c = Card(title)
            lab = label("", wrap=True, selectable=True)
            lab.setTextFormat(Qt.RichText)
            c.body.addWidget(lab)
            c.body.addStretch(1)
            self.sections[k] = lab
            cards.append(c)
        g = QGridLayout()
        g.setSpacing(16)
        for i, c in enumerate(cards[:6]):
            g.addWidget(c, i // 2, i % 2)
        self.body.addLayout(g)

        self.cmp = Card("Four-model comparison", "Hold-out (validation) macro F1 and accuracy")
        self.cmp_model = DataFrameModel()
        t = make_table(self.cmp_model, stretch_all=True)
        self.cmp_table = t
        t.setMinimumHeight(170)
        self.cmp.body.addWidget(t)
        self.body.addLayout(self.row(self.cmp, cards[6]))

        self.mis_card = Card("Incorrectly classified reviews",
                             "Real hold-out errors of each language's best model. Possible reasons "
                             "are derived from the model's own term weights and simple text features.")
        nav = QHBoxLayout()
        nav.addStretch(1)
        self.mis_next = QPushButton("Show other examples")
        self.mis_next.clicked.connect(self._next_examples)
        nav.addWidget(self.mis_next)
        self.mis_card.add_header_widget(self.mis_next)
        self.mis_grid = QGridLayout()
        self.mis_grid.setSpacing(14)
        self.mis_card.body.addLayout(self.mis_grid)
        self.body.addWidget(self.mis_card)
        self.mis_offset = 0

        self.lim = Card("Limitations")
        self.lim_text = label("", wrap=True, selectable=True)
        self.lim_text.setTextFormat(Qt.RichText)
        self.lim.body.addWidget(self.lim_text)
        self.body.addWidget(self.lim)
        state.evaluation_ready.connect(lambda _e: self.on_data(state.bundle))

    # ------------------------------------------------------------------
    def on_analytics(self, res) -> None:
        if state.bundle is not None:
            self.on_data(state.bundle)

    def on_data(self, b) -> None:
        ds = {l: d for l, d in b.datasets.items() if d is not None}
        mc = b.model_comparison
        ev = b.evaluation or {}
        key_points = []

        # dataset
        if ds:
            total = sum(len(d) for d in ds.values())
            items = [f"<b>{num(total)}</b> cleaned reviews: "
                     + ", ".join(f"{l} {num(len(d))}" for l, d in ds.items()) + "."]
            for l in ds:
                q = b.quality.get(l, {})
                if q.get("raw_available"):
                    items.append(f"{l}: {num(q['raw_rows'])} raw records → "
                                 f"{num(q['missing_rows'] + q['blank_rows'])} missing/blank, "
                                 f"{num(q['duplicates_removed'])} duplicates and "
                                 f"{num(q.get('empty_after_cleaning', 0))} empty-after-cleaning "
                                 f"removed.")
            self.sections["dataset"].setText(_ul(items))
            key_points.append(items[0])
        else:
            self.sections["dataset"].setText("No dataset loaded.")

        # patterns
        pat = []
        for l, d in ds.items():
            sh = insights.sentiment_shares(d)
            pat.append(f"<b>{l}</b>: Positive {pct(sh['Positive'])}, Neutral {pct(sh['Neutral'])}, "
                       f"Negative {pct(sh['Negative'])}"
                       + (" — class-balanced source corpus." if insights.is_balanced(b.quality.get(l, {}))
                          else f" — dominated by {sh.idxmax()}."))
        if len(ds) == 2:
            en, ru = (insights.sentiment_shares(ds[l]) for l in config.LANGUAGES)
            hi = "English" if en["Positive"] > ru["Positive"] else "Russian"
            pat.append(f"{hi} has the higher positive share "
                       f"({pct(max(en['Positive'], ru['Positive']))} vs "
                       f"{pct(min(en['Positive'], ru['Positive']))}); this reflects dataset "
                       f"construction rather than a property of either language.")
            key_points.append(pat[-1])
        self.sections["patterns"].setText(_ul(pat) if pat else "—")

        # words
        w = []
        for l in config.LANGUAGES:
            wf = state.analytic("word_frequency", l)
            if wf is not None:
                w.append(f"<b>{l}</b>: " + ", ".join(f"{html.escape(x)} ({c:,})" for x, c in
                                                     zip(wf["display"].head(8), wf["count"].head(8))))
        self.sections["words"].setText(_ul(w) + "<span style='color:gray'>Counts on preprocessed, "
                                       "stemmed text; labels show the most common original word."
                                       "</span>" if w else self._pending())

        # tf-idf
        tf = []
        for l in config.LANGUAGES:
            d = state.analytic("tfidf", l)
            if d is not None:
                d20 = d.head(20)
                bi = d20[d20["ngram"] == 2]
                tf.append(f"<b>{l}</b>: highest mean TF-IDF — "
                          + ", ".join(f"{html.escape(x)} ({s:.4f})" for x, s in
                                      zip(d20["display"].head(6), d20["mean_tfidf"].head(6)))
                          + (f". {len(bi)} of the top 20 are bigrams (e.g. "
                             f"{html.escape(bi['display'].iloc[0])})." if len(bi) else
                             ". All top 20 terms are unigrams."))
        self.sections["tfidf"].setText(_ul(tf) if tf else self._pending())
        tops = []
        for l in config.LANGUAGES:
            d = state.analytic("tfidf", l)
            if d is not None:
                tops.append(f"{l}: " + ", ".join(html.escape(x) for x in d["display"].head(5)))
        if tops:
            key_points.append("Highest mean TF-IDF terms — " + "; ".join(tops) + ".")

        # similarity
        sim = []
        for l in config.LANGUAGES:
            s = state.analytic("similarity", l)
            if s:
                sim.append(insights.similarity_summary_text(l, s))
        self.sections["similarity"].setText(_ul(sim) if sim else self._pending())

        # model comparison & best
        best_lines = []
        if mc is not None:
            d = mc.copy()
            d["Model"] = d["Model"].map(lambda m: config.MODEL_DISPLAY.get(
                config.RESULT_NAME_TO_KEY.get(m, ""), m))
            pv = d.pivot(index="Model", columns="Language", values="Macro F1")
            acc = d.pivot(index="Model", columns="Language", values="Accuracy")
            tbl = pd.DataFrame({"Model": pv.index})
            for l in pv.columns:
                tbl[f"{l} macro F1"] = pv[l].values
                tbl[f"{l} accuracy"] = acc[l].values
            self.cmp_model.formatters = {c: (lambda x: f"{x:.3f}") for c in tbl.columns if c != "Model"}
            self.cmp_model.set_frame(tbl)
            from PySide6.QtWidgets import QHeaderView
            self.cmp_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            for l in config.LANGUAGES:
                k = b.best_model_key(l)
                r = mc[(mc["Language"] == l) & (mc["Model"] == config.MODEL_RESULT_NAME.get(k, ""))]
                if k and not r.empty:
                    r = r.iloc[0]
                    best_lines.append(f"<b>{l}: {config.MODEL_DISPLAY[k]}</b> — macro F1 "
                                      f"{r['Macro F1']:.3f}, accuracy {r['Accuracy']:.3f}, "
                                      f"macro precision {r['Macro Precision']:.3f}, macro recall "
                                      f"{r['Macro Recall']:.3f}.")
                    key_points.append(best_lines[-1])
            for l in config.LANGUAGES:
                best_lines.append(insights.model_ranking_text(mc, l))
        self.sections["best"].setText(_ul(best_lines) if best_lines else
                                      "results/model_comparison.csv not found.")

        # errors from confusion matrices
        cm_all = ev.get("confusion_matrices")
        errs = []
        if cm_all is not None:
            for l in config.LANGUAGES:
                k = b.best_model_key(l)
                d = cm_all[(cm_all["language"] == l) & (cm_all["model"] == k)]
                if d.empty:
                    continue
                cm = d.pivot(index="actual", columns="predicted", values="count").reindex(
                    index=config.SENTIMENTS, columns=config.SENTIMENTS).fillna(0)
                errs.append(f"<b>{l} ({config.MODEL_DISPLAY[k]})</b>: " + insights.confusion_text(cm))
            if errs:
                key_points.append(errs[0].split("</b>: ")[0] + "</b>: " +
                                  errs[0].split("The most frequent error is ")[-1].split(". ")[0] + ".")
        self.sections["errors"].setText(_ul(errs) if errs else
                                        "Confusion matrices have not been generated yet (see "
                                        "Model Evaluation).")

        self.key_text.setText(_ul(key_points) if key_points else self._pending())
        self._fill_examples(b)
        self._limitations(b)

    @staticmethod
    def _pending() -> str:
        return ("<span style='color:gray'>Computing… (results appear automatically)</span>"
                if state.analytics_busy else "<span style='color:gray'>Not available.</span>")

    # ------------------------------------------------------------------
    def _next_examples(self) -> None:
        self.mis_offset += 1
        self._fill_examples(state.bundle)

    def _fill_examples(self, b) -> None:
        clear_layout(self.mis_grid)
        mis = (b.evaluation or {}).get("misclassified_examples")
        if mis is None or mis.empty:
            self.mis_grid.addWidget(label("Misclassified examples become available after the "
                                          "evaluation cache is generated (Model Evaluation page).",
                                          "Muted", wrap=True), 0, 0)
            self.mis_next.setEnabled(False)
            return
        self.mis_next.setEnabled(True)
        col = 0
        for l in config.LANGUAGES:
            d = mis[mis["language"] == l].reset_index(drop=True)
            if d.empty:
                continue
            # prefer clear errors between polar classes first, then the rest
            d["polar"] = d.apply(lambda r: {r["actual"], r["predicted"]} == {"Positive", "Negative"},
                                 axis=1)
            d = d.sort_values(["polar", "selection", "margin"], ascending=[False, True, False])
            for j in range(2):
                r = d.iloc[(self.mis_offset * 2 + j) % len(d)]
                self.mis_grid.addWidget(self._example(r, l), j, col)
            col += 1

    def _example(self, r, lang) -> Card:
        t = themes.theme
        c = Card()
        top = QHBoxLayout()
        top.addWidget(Badge(lang, t.language(lang)))
        top.addWidget(Badge(f"Actual: {r['actual']}", t.sentiment(r["actual"])))
        top.addWidget(Badge(f"Predicted: {r['predicted']}", t.sentiment(r["predicted"])))
        top.addStretch(1)
        top.addWidget(label(f"{config.MODEL_DISPLAY.get(r['model'], r['model'])} · "
                            f"doc #{int(r['doc_index']) + 1}", "Faint"))
        c.body.addLayout(top)
        text = html.unescape(str(r["review_text"]))
        lab = label(html.escape(text if len(text) < 600 else text[:597] + "…"), "ReviewText",
                    wrap=True, selectable=True)
        c.body.addWidget(lab)
        c.body.addWidget(label("Possible reasons", "KpiLabel"))
        rs = label(_ul(html.escape(x) for x in insights.misclassification_reasons(r, lang)),
                   wrap=True, selectable=True)
        rs.setTextFormat(Qt.RichText)
        c.body.addWidget(rs)
        c.body.addStretch(1)
        return c

    def _limitations(self, b) -> None:
        meta = (b.evaluation or {}).get("metadata", {})
        items = [
            "Performance is measured on a single stratified 20% hold-out split that was also used "
            "to choose the best model; there is no separate untouched test set or cross-validation, "
            "so the reported scores may be slightly optimistic.",
            "Models use bag-of-words TF-IDF features (unigrams and bigrams). Word order beyond "
            "two-word phrases, sarcasm and context are not represented.",
            "Stemming merges word forms; for Russian, Snowball stemming can over-truncate rich "
            "morphology (e.g. different words sharing one stem).",
        ]
        en = b.datasets.get("English")
        if en is not None:
            sh = insights.sentiment_shares(en)
            items.append(f"The English data is imbalanced ({pct(sh['Positive'])} Positive), which "
                         f"explains the large gap between accuracy and macro F1 for English models.")
        if insights.is_balanced(b.quality.get("Russian", {})):
            items.append("The Russian corpus is class-balanced by construction and limited to "
                         "women's clothing and accessories; its class proportions are not natural "
                         "frequencies and the two datasets come from different product domains.")
        items.append("English labels are derived from star ratings, which do not always match the "
                      "tone of the text (a source of label noise).")
        items.append("The text-cleaning step was reconstructed from the stored cleaned data "
                     "(≈99.97% exact agreement); a handful of edge cases such as e-mail addresses "
                     "and censored words are tokenised slightly differently at prediction time.")
        if any(k == "random_forest" for k in config.MODEL_KEYS):
            items.append("The Random Forest models are very large on disk (up to ~800 MB) and slow "
                         "to load, which limits their practicality in deployment.")
        self.lim_text.setText(_ul(items))
