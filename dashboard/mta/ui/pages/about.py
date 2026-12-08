from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout

from ... import config
from ..theme import themes
from ..widgets import Badge, Card, label
from .base import BasePage

TECHNIQUES = ["Text Preprocessing", "Tokenization", "Stopword Removal", "Stemming",
              "Word Frequency Analysis", "TF-IDF", "Cosine Similarity",
              "Machine Learning Classification"]


class AboutPage(BasePage):
    title = "About Project"

    def build(self) -> None:
        hero = Card()
        hero.body.addWidget(label("Multilingual Text Analytics and Sentiment Analysis", "SectionTitle"))
        hero.body.addWidget(label("Text mining and sentiment classification of real English and "
                                  "Russian customer reviews.", "Muted", wrap=True))
        g = QGridLayout()
        g.setHorizontalSpacing(24)
        g.setVerticalSpacing(8)
        rows = [("Project", "Multilingual Text Analytics and Sentiment Analysis"),
                ("Languages", "English and Russian"),
                ("Domain", "Customer / product reviews"),
                ("Sentiment categories", "Positive · Negative · Neutral")]
        for i, (k, v) in enumerate(rows):
            g.addWidget(label(k, "Muted"), i, 0)
            g.addWidget(label(v), i, 1)
        g.setColumnStretch(1, 1)
        hero.body.addLayout(g)
        self.body.addWidget(hero)

        tech = Card("Techniques")
        self.tech_row = QGridLayout()
        self.tech_row.setSpacing(8)
        self.tech_badges = []
        for i, tname in enumerate(TECHNIQUES):
            b = Badge(tname)
            self.tech_badges.append(b)
            self.tech_row.addWidget(b, i // 4, i % 4, Qt.AlignLeft)
        tech.body.addLayout(self.tech_row)
        models = Card("Models")
        mg = QGridLayout()
        mg.setVerticalSpacing(8)
        for i, k in enumerate(config.MODEL_KEYS):
            dot = label("●")
            dot.setStyleSheet(f"color:{themes.theme.model(k)}")
            mg.addWidget(dot, i, 0)
            mg.addWidget(label(config.MODEL_DISPLAY[k]), i, 1)
        mg.setColumnStretch(1, 1)
        models.body.addLayout(mg)
        self.body.addLayout(self.row(tech, models, stretch=[3, 2]))

        self.pipe = Card("Pipeline details", "Read from the saved model files and evaluation cache")
        self.pipe_text = label("", wrap=True, selectable=True)
        self.pipe_text.setTextFormat(Qt.RichText)
        self.pipe.body.addWidget(self.pipe_text)
        self.files = Card("Data sources", "Files loaded by this dashboard")
        self.files_text = label("", wrap=True, selectable=True)
        self.files_text.setTextFormat(Qt.RichText)
        self.files.body.addWidget(self.files_text)
        self.body.addLayout(self.row(self.pipe, self.files))
        self.body.addStretch(1)

    def on_data(self, b) -> None:
        meta = (b.evaluation or {}).get("metadata", {})
        lines = ["<b>Preprocessing</b>: lowercase → URL removal → keep language alphabet → "
                 "whitespace tokenisation → NLTK stopword removal (negations kept: <i>not, no, nor</i> "
                 "/ <i>не, нет, ни, никогда</i>) → drop 1-letter tokens → Snowball stemming.",
                 "<b>Hold-out split</b>: stratified by sentiment, 20% test, random_state = 42."]
        for lang, m in meta.get("languages", {}).items():
            v = m.get("vectorizer")
            if v:
                ng = v.get("ngram_range")
                lines.append(f"<b>{lang} vectorizer</b>: {v['type']}, {v['vocabulary_size']:,} "
                             f"features, n-grams {tuple(ng) if ng else '—'}, min_df {v.get('min_df')}, "
                             f"sublinear TF {v.get('sublinear_tf')}; trained on "
                             f"{m['train_size']:,} reviews, evaluated on {m['holdout_size']:,}.")
        if not meta:
            lines.append("Generate the evaluation cache (Model Evaluation page) to show vectorizer "
                         "details read from the saved models.")
        self.pipe_text.setText("<br><br>".join(lines))
        t = themes.theme
        rows = []
        for s in b.statuses:
            mark = (f"<span style='color:{t.success}'>●</span>" if s.ok
                    else f"<span style='color:{t.error}'>●</span>")
            extra = f" — {s.message}" if s.message and not s.ok else (
                f" ({s.rows:,} rows)" if s.rows is not None else "")
            rows.append(f"{mark} {s.label}: <span style='color:{t.text_muted}'>{s.path.name}</span>{extra}")
        rows.append(f"<br><span style='color:{t.text_muted}'>Project folder: {config.PROJECT_ROOT}</span>")
        self.files_text.setText("<br>".join(rows))
