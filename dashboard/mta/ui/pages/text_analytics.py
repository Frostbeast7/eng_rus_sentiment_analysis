from __future__ import annotations

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QPlainTextEdit, QProgressBar, QPushButton,
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from ... import config
from ...core import analytics, insights
from .. import charts, workers
from ..state import state
from ..theme import themes
from ..widgets import (Badge, Banner, Card, ChartCard, DataFrameModel, InsightBox, KpiCard, label,
                       make_table)
from .base import BasePage


class TextAnalyticsPage(BasePage):
    title = "Text Analytics"
    languages = config.LANGUAGES

    def build(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.body.addWidget(self.tabs)
        self.tabs.addTab(self._build_freq(), "A · Word Frequency")
        self.tabs.addTab(self._build_tfidf(), "B · TF-IDF Analysis")
        self.tabs.addTab(self._build_length(), "C · Document Length")
        self.tabs.addTab(self._build_similarity(), "D · Document Similarity")

    @staticmethod
    def _tab() -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 14, 0, 0)
        lay.setSpacing(16)
        return w, lay

    # ================================================================ A
    def _build_freq(self) -> QWidget:
        w, lay = self._tab()
        self.freq_note = Banner(
            "Counts are computed on the <b>preprocessed</b> text the models were trained on "
            "(stopwords removed, negations kept, Snowball-stemmed). Each stem is labelled with "
            "its most frequent original word; hover a bar to see the stem and document frequency.")
        lay.addWidget(self.freq_note)
        self.freq_charts = {l: ChartCard(f"Top 20 frequent {l} words", "", 540)
                            for l in config.LANGUAGES}
        lay.addLayout(self.row(*self.freq_charts.values()))
        self.freq_insight = InsightBox("What the frequencies show")
        lay.addWidget(self.freq_insight)
        return w

    # ================================================================ B
    def _build_tfidf(self) -> QWidget:
        w, lay = self._tab()
        lay.addWidget(Banner(
            "Scores are the <b>mean TF-IDF weight</b> of each term across all reviews of a "
            "language, using the vectorizer stored inside that language's saved model pipeline "
            "(unigrams + bigrams, sublinear TF, 20,000 features). English and Russian use separate "
            "vector spaces and are never compared directly."))
        self.tfidf_charts = {l: ChartCard(f"Top 20 {l} TF-IDF terms", "", 540)
                             for l in config.LANGUAGES}
        lay.addLayout(self.row(*self.tfidf_charts.values()))
        self.tfidf_card = Card("TF-IDF scores", "Selected language (top bar) · top 20 terms")
        self.tfidf_model = DataFrameModel()
        self.tfidf_table = make_table(self.tfidf_model)
        self.tfidf_table.setMinimumHeight(300)
        self.tfidf_card.body.addWidget(self.tfidf_table)
        lay.addWidget(self.tfidf_card)
        return w

    # ================================================================ C
    def _build_length(self) -> QWidget:
        w, lay = self._tab()
        self.k_avg = KpiCard("Average length", "text")
        self.k_med = KpiCard("Median length", "text")
        self.k_min = KpiCard("Minimum length", "text")
        self.k_max = KpiCard("Maximum length", "text")
        lay.addLayout(self.grid([self.k_avg, self.k_med, self.k_min, self.k_max], cols=4))
        self.len_hist = ChartCard("Review length distribution",
                                  "Share of reviews by number of words (original text); "
                                  "longest 1% grouped into the last bin", 300)
        self.len_card = Card("English vs Russian comparison", "Words per review (original text)")
        self.len_model = DataFrameModel()
        t = make_table(self.len_model, stretch_all=True)
        t.setMinimumHeight(260)
        self.len_card.body.addWidget(t)
        lay.addLayout(self.row(self.len_hist, self.len_card, stretch=[3, 2]))
        self.len_insight = InsightBox("Interpretation")
        lay.addWidget(self.len_insight)
        return w

    # ================================================================ D
    def _build_similarity(self) -> QWidget:
        w, lay = self._tab()
        lay.addWidget(Banner(
            "Cosine similarity between TF-IDF vectors produced by the selected language's saved "
            "vectorizer. Only reviews of the <b>same language</b> can be compared, because each "
            "language has its own vocabulary and vector space."))
        self.sim_side = {}
        pickers = QHBoxLayout()
        pickers.setSpacing(16)
        for key in ("A", "B"):
            c = Card(f"Document {key}")
            top = QHBoxLayout()
            spin = QSpinBox()
            spin.setMinimum(1)
            spin.setMinimumWidth(120)
            spin.setPrefix("Doc # ")
            top.addWidget(spin)
            rnd = QPushButton("Random")
            top.addWidget(rnd)
            top.addStretch(1)
            badge = Badge("")
            top.addWidget(badge)
            c.body.addLayout(top)
            txt = QPlainTextEdit(readOnly=True)
            txt.setMinimumHeight(150)
            c.body.addWidget(txt)
            spin.valueChanged.connect(lambda _v, k=key: self._show_doc(k))
            rnd.clicked.connect(lambda _c=False, k=key: self._random(k))
            self.sim_side[key] = {"spin": spin, "text": txt, "badge": badge}
            pickers.addWidget(c)
        lay.addLayout(pickers)
        actions = QHBoxLayout()
        self.btn_compare = QPushButton("Compute similarity")
        self.btn_compare.setObjectName("Primary")
        self.btn_compare.clicked.connect(self._compare)
        self.btn_nearest = QPushButton("Find most similar review to Document A")
        self.btn_nearest.clicked.connect(self._nearest)
        self.btn_pair = QPushButton("Random pair")
        self.btn_pair.clicked.connect(lambda: (self._random("A", False), self._random("B")))
        actions.addWidget(self.btn_compare)
        actions.addWidget(self.btn_nearest)
        actions.addWidget(self.btn_pair)
        actions.addStretch(1)
        self.sim_status = label("", "Muted")
        actions.addWidget(self.sim_status)
        lay.addLayout(actions)

        res = Card("Similarity result")
        g = QGridLayout()
        g.setHorizontalSpacing(24)
        self.sim_score = label("—", "BigScore")
        g.addWidget(self.sim_score, 0, 0, 2, 1)
        self.sim_band = Badge("")
        g.addWidget(self.sim_band, 0, 1, Qt.AlignLeft)
        self.sim_bar = QProgressBar()
        self.sim_bar.setRange(0, 1000)
        self.sim_bar.setTextVisible(False)
        self.sim_bar.setFixedHeight(8)
        g.addWidget(self.sim_bar, 1, 1)
        g.setColumnStretch(1, 1)
        res.body.addLayout(g)
        self.sim_expl = label("Select two reviews and press Compute similarity.", wrap=True)
        res.body.addWidget(self.sim_expl)
        self.sim_terms = label("", "Muted", wrap=True, selectable=True)
        res.body.addWidget(self.sim_terms)
        lay.addWidget(res)
        self.sim_summary = InsightBox("Corpus-level similarity finding")
        lay.addWidget(self.sim_summary)
        return w

    # ================================================================ data
    def on_data(self, b) -> None:
        self._fill_length(b)
        self._setup_similarity(b)

    def on_language(self, lang: str) -> None:
        self._fill_length(state.bundle)
        self._setup_similarity(state.bundle)
        self.on_analytics(state.analytics)

    def on_analytics(self, res) -> None:
        if not res and state.analytics_busy:
            return
        busy = state.analytics_busy
        for lang in config.LANGUAGES:
            wf = state.analytic("word_frequency", lang)
            tf = state.analytic("tfidf", lang)
            self.freq_charts[lang].set_renderer(self._hbar_renderer(
                wf, "count", lambda v: f"{v:,.0f}",
                lambda r: f"{r.display}  (stem: {r.term})\n{r['count']:,} occurrences · "
                          f"{r.documents:,} reviews · {r.share_of_tokens:.2%} of tokens",
                state.analytic_error("word_frequency", lang), lang, busy))
            self.tfidf_charts[lang].set_renderer(self._hbar_renderer(
                tf, "mean_tfidf", lambda v: f"{v:.4f}",
                lambda r: f"{r.display}  (stem: {r.term})\nmean TF-IDF {r.mean_tfidf:.4f} · "
                          f"IDF {r.idf:.2f} · in {r.documents:,} reviews",
                state.analytic_error("tfidf", lang), lang, busy))
        tf = state.analytic("tfidf", self.language)
        if tf is not None:
            v = tf.head(20)[["display", "term", "mean_tfidf", "idf", "documents", "ngram"]].copy()
            v.columns = ["Term", "Stem", "Mean TF-IDF", "IDF", "Reviews containing", "n-gram"]
            v.insert(0, "Rank", range(1, len(v) + 1))
            self.tfidf_model.formatters = {"Mean TF-IDF": lambda x: f"{x:.5f}",
                                           "IDF": lambda x: f"{x:.3f}",
                                           "Reviews containing": lambda x: f"{int(x):,}"}
            self.tfidf_model.set_frame(v)
            self.tfidf_card.set_subtitle(f"{self.language} · top 20 terms by mean TF-IDF")
        self._freq_text()
        s = state.analytic("similarity", self.language)
        if s:
            self.sim_summary.set_text(insights.similarity_summary_text(self.language, s))
        elif busy:
            self.sim_summary.set_text("Computing corpus similarity statistics…")

    def _hbar_renderer(self, df, col, fmt, tip, err, lang, busy):
        def r(fig, t, hv):
            if df is None:
                charts.message(fig, t, f"Could not compute: {err}" if err and not busy
                               else "Computing…")
                return
            d = df.head(20)
            ax = fig.add_subplot(111)
            charts.hbar(ax, t, hv, list(d["display"]), list(d[col]), t.language(lang), fmt,
                        [tip(row) for _, row in d.iterrows()])
        return r

    def _freq_text(self) -> None:
        parts = []
        for lang in config.LANGUAGES:
            wf = state.analytic("word_frequency", lang)
            if wf is None:
                continue
            top5 = ", ".join(f"“{d}”" for d in wf["display"].head(5))
            parts.append(f"The five most frequent {lang} terms are {top5}; together the top 20 "
                         f"account for {wf['share_of_tokens'].head(20).sum():.1%} of all {lang} "
                         f"tokens after preprocessing.")
            neg = wf[wf["term"].isin(["not", "no", "не", "нет"])]
            if not neg.empty:
                r = neg.iloc[0]
                parts.append(f"The negation “{r.display}” ranks #{int(neg.index[0]) + 1} in {lang} "
                             f"(it appears in {r.documents:,} reviews), which is why negations "
                             f"were kept during stopword removal.")
        self.freq_insight.set_text(" ".join(parts) or "Word frequencies are being computed…")

    # ---------------------------------------------------------------- C
    def _fill_length(self, b) -> None:
        df = b.datasets.get(self.language)
        stats = {l: analytics.length_stats(d) for l, d in b.datasets.items() if d is not None}
        if df is not None:
            s = stats[self.language]
            col = themes.theme.language(self.language)
            self.k_avg.set(f"{s['mean_words']:.1f} words", f"{s['mean_chars']:.0f} characters on average", col)
            self.k_med.set(f"{s['median_words']:.0f} words", f"95% of reviews ≤ {s['p95_words']:.0f} words", col)
            self.k_min.set(f"{s['min_words']} words", f"{self.language} reviews", col)
            self.k_max.set(f"{s['max_words']:,} words", f"{self.language} reviews", col)
        rows = []
        for l, s in stats.items():
            rows.append({"Language": l, "Reviews": s["documents"], "Mean": s["mean_words"],
                         "Median": s["median_words"], "Min": s["min_words"], "Max": s["max_words"],
                         "95th pct": s["p95_words"], "Tokens after cleaning": s["mean_clean_tokens"]})
        tbl = pd.DataFrame(rows)
        self.len_model.formatters = {c: (lambda x: f"{x:,.1f}") for c in
                                     ("Mean", "Median", "95th pct", "Tokens after cleaning")}
        self.len_model.formatters["Reviews"] = lambda x: f"{int(x):,}"
        self.len_model.set_frame(tbl)
        avail = {l: d for l, d in b.datasets.items() if d is not None}
        if avail:
            cap = float(np.percentile(pd.concat([d["word_count"] for d in avail.values()]), 99))
            bins = np.linspace(0, max(cap, 10), 41)

            def r(fig, t, hv):
                ax = fig.add_subplot(111)
                charts.overlay_hist(ax, t, hv, [(l, d["word_count"].values, t.language(l))
                                                for l, d in avail.items()], bins, "Words per review")
            self.len_hist.set_renderer(r)
        if len(stats) == 2:
            e, r_ = stats["English"], stats["Russian"]
            longer = "English" if e["mean_words"] > r_["mean_words"] else "Russian"
            ratio = max(e["mean_words"], r_["mean_words"]) / max(min(e["mean_words"], r_["mean_words"]), 1e-9)
            self.len_insight.set_text(
                f"{longer} reviews are longer on average ({ratio:.1f}× the mean word count of the "
                f"other language: {e['mean_words']:.1f} vs {r_['mean_words']:.1f} words). Both "
                f"distributions are right-skewed — the mean exceeds the median "
                f"(English {e['median_words']:.0f}, Russian {r_['median_words']:.0f}) because a "
                f"small number of very long reviews pull it up. After preprocessing, an average "
                f"review keeps {e['mean_clean_tokens']:.1f} (English) and "
                f"{r_['mean_clean_tokens']:.1f} (Russian) tokens for the models.")

    # ---------------------------------------------------------------- D
    def _setup_similarity(self, b) -> None:
        df = b.datasets.get(self.language)
        enabled = df is not None
        for side in self.sim_side.values():
            side["spin"].setEnabled(enabled)
        self.btn_compare.setEnabled(enabled)
        self.btn_nearest.setEnabled(enabled)
        if not enabled:
            self.sim_expl.setText(f"The {self.language} dataset is not available.")
            return
        rng = np.random.default_rng(7)
        for k, side in self.sim_side.items():
            side["spin"].blockSignals(True)
            side["spin"].setMaximum(len(df))
            side["spin"].setValue(int(rng.integers(1, len(df) + 1)))
            side["spin"].blockSignals(False)
            self._show_doc(k)
        self._reset_result()

    def _reset_result(self) -> None:
        self.sim_score.setText("—")
        self.sim_band.set("")
        self.sim_bar.setValue(0)
        self.sim_expl.setText("Select two reviews and press Compute similarity.")
        self.sim_terms.setText("")

    def _doc(self, key):
        df = state.bundle.datasets.get(self.language)
        return df.iloc[self.sim_side[key]["spin"].value() - 1]

    def _show_doc(self, key) -> None:
        if state.bundle is None or state.bundle.datasets.get(self.language) is None:
            return
        r = self._doc(key)
        side = self.sim_side[key]
        side["text"].setPlainText(r["review_text"])
        side["badge"].set(r["sentiment"], themes.theme.sentiment(r["sentiment"]))
        self._reset_result()

    def _random(self, key, reset=True) -> None:
        spin = self.sim_side[key]["spin"]
        spin.setValue(int(np.random.default_rng().integers(1, spin.maximum() + 1)))

    def _compare(self) -> None:
        a, b = self._doc("A"), self._doc("B")
        lang = self.language
        self.sim_status.setText("Computing…")
        self.btn_compare.setEnabled(False)
        workers.run(analytics.pair_similarity, lang, a["cleaned_text"], b["cleaned_text"],
                    on_done=lambda r: self._show_result(r, a, b),
                    on_error=self._sim_error)

    def _sim_error(self, msg) -> None:
        self.btn_compare.setEnabled(True)
        self.btn_nearest.setEnabled(True)
        self.sim_status.setText("")
        self.sim_expl.setText(f"Similarity could not be computed: {msg.splitlines()[0]}")

    def _show_result(self, r, a, b) -> None:
        self.btn_compare.setEnabled(True)
        self.sim_status.setText("")
        if self._doc("A")["doc_index"] != a["doc_index"] or self._doc("B")["doc_index"] != b["doc_index"]:
            return
        s = r["score"]
        band, text = insights.similarity_band(s)
        t = themes.theme
        self.sim_score.setText(f"{s:.3f}")
        self.sim_band.set(f"{band} similarity", t.accent)
        self.sim_bar.setValue(int(round(s * 1000)))
        same = a["sentiment"] == b["sentiment"]
        extra = ""
        if a["doc_index"] == b["doc_index"]:
            extra = " Both selections are the same review."
        elif r["empty"]:
            extra = (" At least one review has no terms in the model vocabulary after "
                     "preprocessing, so similarity is 0 by definition.")
        self.sim_expl.setText(
            f"{text} Document A has {r['terms_a']} and Document B {r['terms_b']} vocabulary terms. "
            f"The two reviews {'share the same' if same else 'have different'} sentiment labels "
            f"({a['sentiment']} / {b['sentiment']}); similarity measures shared vocabulary, "
            f"not agreement in opinion.{extra}")
        self.sim_terms.setText("Shared terms (stemmed, by contribution): "
                               + (", ".join(r["shared_terms"]) if r["shared_terms"] else "none"))

    def _nearest(self) -> None:
        df = state.bundle.datasets.get(self.language)
        idx = self.sim_side["A"]["spin"].value() - 1
        self.sim_status.setText("Searching all reviews (first run vectorises the corpus)…")
        self.btn_nearest.setEnabled(False)
        workers.run(analytics.most_similar, self.language, df, idx, 1,
                    on_done=self._nearest_done, on_error=self._sim_error)

    def _nearest_done(self, res) -> None:
        self.btn_nearest.setEnabled(True)
        self.sim_status.setText("")
        if res.empty:
            return
        self.sim_side["B"]["spin"].setValue(int(res.iloc[0]["doc_index"]) + 1)
        self._compare()
