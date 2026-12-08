from __future__ import annotations

import numpy as np

from ... import config
from ...core import insights
from .. import charts
from ..widgets import ChartCard, InsightBox, KpiCard
from .base import BasePage


class OverviewPage(BasePage):
    title = "Overview"

    def build(self) -> None:
        self.k_total = KpiCard("Total Reviews", "database")
        self.k_en = KpiCard("English Reviews", "globe")
        self.k_ru = KpiCard("Russian Reviews", "globe")
        self.k_pos = KpiCard("Positive Reviews", "smile")
        self.k_neg = KpiCard("Negative Reviews", "frown")
        self.k_neu = KpiCard("Neutral Reviews", "meh")
        self.body.addLayout(self.grid([self.k_total, self.k_en, self.k_ru,
                                       self.k_pos, self.k_neg, self.k_neu], cols=6))
        self.k_missing = KpiCard("Missing / blank records (raw)", "alert")
        self.k_dupes = KpiCard("Duplicate records removed", "results")
        self.k_status = KpiCard("Dataset status", "check")
        self.body.addLayout(self.grid([self.k_missing, self.k_dupes, self.k_status], cols=3))

        self.c_donut = ChartCard("Overall sentiment distribution",
                                 "Share of all cleaned reviews, both languages", 270)
        self.c_lang = ChartCard("English vs Russian review counts", "Cleaned reviews per language", 270)
        self.c_group = ChartCard("Sentiment distribution by language",
                                 "Number of reviews per sentiment class", 270)
        self.c_volume = ChartCard("Review volume through the cleaning pipeline",
                                  "Records remaining after each data-preparation step", 270)
        self.body.addLayout(self.row(self.c_donut, self.c_lang))
        self.body.addLayout(self.row(self.c_group, self.c_volume))
        self.insight = InsightBox("Interpretation")
        self.body.addWidget(self.insight)

    def on_data(self, b) -> None:
        ds = {k: v for k, v in b.datasets.items() if v is not None}
        comb = b.combined
        total = len(comb)
        counts = comb["sentiment"].value_counts().reindex(config.SENTIMENTS).fillna(0).astype(int)
        t = self._t()
        self.k_total.set(f"{total:,}", f"{len(ds)} of 2 language datasets loaded")
        for card, lang in ((self.k_en, "English"), (self.k_ru, "Russian")):
            if lang in ds:
                card.set(f"{len(ds[lang]):,}", f"{len(ds[lang]) / max(total, 1):.1%} of all reviews",
                         t.language(lang))
            else:
                card.set("—", "Dataset not available")
        for card, s in ((self.k_pos, "Positive"), (self.k_neg, "Negative"), (self.k_neu, "Neutral")):
            card.set(f"{counts[s]:,}", f"{counts[s] / max(total, 1):.1%} of all reviews", t.sentiment(s))

        q = b.quality
        def qv(lang, key):
            return q.get(lang, {}).get(key)
        miss = [(l, (qv(l, "missing_rows") or 0) + (qv(l, "blank_rows") or 0))
                for l in config.LANGUAGES if qv(l, "raw_available")]
        if miss:
            self.k_missing.set(f"{sum(v for _, v in miss):,}",
                               " · ".join(f"{l[:2].upper()} {v:,}" for l, v in miss)
                               + " — dropped before analysis")
        else:
            self.k_missing.set("—", "Raw source files not found")
        dup = [(l, qv(l, "duplicates_removed")) for l in config.LANGUAGES
               if qv(l, "duplicates_removed") is not None]
        if dup:
            empty = sum(qv(l, "empty_after_cleaning") or 0 for l in config.LANGUAGES)
            self.k_dupes.set(f"{sum(v for _, v in dup):,}",
                             " · ".join(f"{l[:2].upper()} {v:,}" for l, v in dup)
                             + (f"; {empty:,} more empty after text cleaning" if empty else ""))
        else:
            self.k_dupes.set("—", "Raw source files not found")
        missing = b.missing
        data_missing = [s for s in missing if "dataset" in s.label.lower()]
        if data_missing:
            self.k_status.set("Incomplete", f"{len(data_missing)} dataset file(s) missing", t.error)
        elif missing:
            self.k_status.set("Loaded", f"{len(missing)} optional output(s) missing", t.warning)
        else:
            self.k_status.set("Ready", "All datasets, models and results found", t.success)

        def r_donut(fig, th, hv):
            ax = fig.add_subplot(111)
            charts.donut(ax, th, hv, list(config.SENTIMENTS), counts.values,
                         [th.sentiment(s) for s in config.SENTIMENTS], f"{total:,}", "reviews")
        self.c_donut.set_renderer(r_donut)

        langs = [l for l in config.LANGUAGES if l in ds]

        def r_lang(fig, th, hv):
            ax = fig.add_subplot(111)
            charts.style(ax, th, "y")
            vals = [len(ds[l]) for l in langs]
            bars = ax.bar(langs, vals, width=0.42, color=[th.language(l) for l in langs])
            for bar, l, v in zip(bars, langs, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,}", ha="center", va="bottom",
                        color=th.text, fontsize=9)
                hv.add(bar, f"{l}: {v:,} reviews ({v / total:.1%})")
            ax.set_ylim(0, max(vals) * 1.15)
            ax.yaxis.set_major_formatter(charts.FuncFormatter(charts.compact))
            ax.tick_params(axis="x", colors=th.text)
        self.c_lang.set_renderer(r_lang)

        def r_group(fig, th, hv):
            ax = fig.add_subplot(111)
            series = []
            for s in config.SENTIMENTS:
                series.append((s, [int((ds[l]["sentiment"] == s).sum()) for l in langs],
                               th.sentiment(s)))
            charts.grouped_bars(ax, th, hv, langs, series, legend_loc="upper left")
        self.c_group.set_renderer(r_group)

        stages = ["Raw records", "Valid text", "After de-duplication", "Final cleaned"]

        def r_volume(fig, th, hv):
            ax = fig.add_subplot(111)
            series = []
            for l in langs:
                ql = q.get(l, {})
                if not ql.get("raw_available"):
                    continue
                raw = ql["raw_rows"]
                valid = raw - ql["missing_rows"] - ql["blank_rows"]
                dedup = valid - ql["duplicates_removed"]
                series.append((l, [raw, valid, dedup, ql["final_rows"]], th.language(l)))
            if not series:
                charts.message(fig, th, "Raw source files not found")
                fig.delaxes(ax)
                return
            charts.grouped_bars(ax, th, hv, stages, series, label_values=False,
                                legend_loc="upper right")
            ax.tick_params(axis="x", labelsize=8)
        self.c_volume.set_renderer(r_volume)

        self.insight.set_text(insights.overview_text(b.datasets, q))

    @staticmethod
    def _t():
        from ..theme import themes
        return themes.theme
