from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QHBoxLayout

from ... import config
from ...core import insights
from .. import charts
from ..theme import themes
from ..widgets import Card, ChartCard, InsightBox, KpiCard, label
from .base import BasePage


class SentimentPage(BasePage):
    title = "Sentiment Analysis"
    languages = ("All languages", "English", "Russian")

    def build(self) -> None:
        bar = Card()
        row = QHBoxLayout()
        row.addWidget(label("Sentiment classes", "KpiLabel"))
        self.checks = {}
        for s in config.SENTIMENTS:
            c = QCheckBox(s)
            c.setChecked(True)
            c.toggled.connect(lambda _v: self.on_data(self._b()))
            self.checks[s] = c
            row.addWidget(c)
        row.addStretch(1)
        self.scope = label("", "Muted")
        row.addWidget(self.scope)
        bar.body.addLayout(row)
        self.body.addWidget(bar)

        self.kpis = {s: KpiCard(f"{s} reviews", {"Positive": "smile", "Negative": "frown",
                                                  "Neutral": "meh"}[s]) for s in config.SENTIMENTS}
        self.body.addLayout(self.grid(list(self.kpis.values()), cols=3))

        self.c_overall = ChartCard("Overall sentiment distribution", "", 260)
        self.c_pct = ChartCard("Sentiment percentage by language",
                               "Each bar sums to 100% of that language's reviews", 260)
        self.body.addLayout(self.row(self.c_overall, self.c_pct))
        self.c_en = ChartCard("English sentiment distribution", "Number of reviews", 250)
        self.c_ru = ChartCard("Russian sentiment distribution", "Number of reviews", 250)
        self.body.addLayout(self.row(self.c_en, self.c_ru))
        self.c_cmp = ChartCard("English vs Russian sentiment comparison",
                               "Percentage of each language's reviews — comparable despite the "
                               "different dataset sizes", 280)
        self.body.addWidget(self.c_cmp)
        self.insight = InsightBox("Interpretation")
        self.body.addWidget(self.insight)

    def _b(self):
        from ..state import state
        return state.bundle

    def _selected(self):
        return [s for s in config.SENTIMENTS if self.checks[s].isChecked()]

    def on_data(self, b) -> None:
        if b is None:
            return
        sel = self._selected()
        ds = {l: d for l, d in b.datasets.items() if d is not None}
        scope_df = ds.get(self.language) if self.language in config.LANGUAGES else b.combined
        scope_name = self.language if self.language in config.LANGUAGES else "both languages"
        if scope_df is None:
            scope_df = b.combined.iloc[0:0]
        self.scope.setText(f"Scope of cards and overall chart: <b>{scope_name}</b>")
        n = len(scope_df)
        t = themes.theme
        for s, card in self.kpis.items():
            c = int((scope_df["sentiment"] == s).sum())
            card.set(f"{c:,}" if s in sel else "—",
                     f"{c / max(n, 1):.1%} of {scope_name} reviews" if s in sel else "Filtered out",
                     t.sentiment(s))
        self.c_overall.set_subtitle(f"{scope_name.capitalize()} · selected classes")

        counts = scope_df["sentiment"].value_counts()

        def r_overall(fig, th, hv):
            if not sel:
                charts.message(fig, th, "Select at least one sentiment class")
                return
            ax = fig.add_subplot(111)
            vals = [int(counts.get(s, 0)) for s in sel]
            charts.donut(ax, th, hv, sel, vals, [th.sentiment(s) for s in sel],
                         f"{sum(vals):,}", "reviews")
        self.c_overall.set_renderer(r_overall)

        def lang_bar(lang):
            def r(fig, th, hv):
                d = ds.get(lang)
                if d is None:
                    charts.message(fig, th, f"{lang} dataset not available")
                    return
                if not sel:
                    charts.message(fig, th, "Select at least one sentiment class")
                    return
                ax = fig.add_subplot(111)
                charts.style(ax, th, "y")
                vals = [int((d["sentiment"] == s).sum()) for s in sel]
                bars = ax.bar(sel, vals, width=0.5, color=[th.sentiment(s) for s in sel])
                for b_, s, v in zip(bars, sel, vals):
                    ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:,}\n{v / len(d):.1%}",
                            ha="center", va="bottom", fontsize=8, color=th.text_muted)
                    hv.add(b_, f"{lang} · {s}: {v:,} ({v / len(d):.1%})")
                ax.set_ylim(0, max(vals) * 1.25 if vals else 1)
                ax.yaxis.set_major_formatter(charts.FuncFormatter(charts.compact))
                ax.tick_params(axis="x", colors=th.text)
            return r
        self.c_en.set_renderer(lang_bar("English"))
        self.c_ru.set_renderer(lang_bar("Russian"))

        langs = [l for l in config.LANGUAGES if l in ds]

        def shares(l):
            return insights.sentiment_shares(ds[l])

        def r_pct(fig, th, hv):
            ax = fig.add_subplot(111)
            parts = [(s, [shares(l)[s] for l in langs], th.sentiment(s)) for s in config.SENTIMENTS
                     if s in sel]
            if not parts:
                charts.message(fig, th, "Select at least one sentiment class")
                fig.delaxes(ax)
                return
            charts.stacked_100(ax, th, hv, langs, parts)
        self.c_pct.set_renderer(r_pct)

        def r_cmp(fig, th, hv):
            if not sel:
                charts.message(fig, th, "Select at least one sentiment class")
                return
            ax = fig.add_subplot(111)
            series = [(l, [shares(l)[s] for s in sel], th.language(l)) for l in langs]
            charts.grouped_bars(ax, th, hv, sel, series, fmt=lambda v: f"{v:.1%}",
                                legend_loc="upper left")
            ax.yaxis.set_major_formatter(charts.FuncFormatter(lambda v, p: f"{v:.0%}"))
        self.c_cmp.set_renderer(r_cmp)
        self.insight.set_text(insights.sentiment_text(b.datasets, b.quality))
