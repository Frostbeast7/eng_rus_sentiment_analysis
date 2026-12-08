"""Turns computed results into short written interpretations.

Every sentence is built only from numbers passed in; no outcome is assumed.
Statements stay descriptive (what the data shows) and avoid cultural or
linguistic generalisations.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from .. import config


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def num(x) -> str:
    return f"{int(x):,}"


def sentiment_shares(df: pd.DataFrame) -> pd.Series:
    s = df["sentiment"].value_counts(normalize=True)
    return s.reindex(config.SENTIMENTS).fillna(0.0)


def is_balanced(quality: dict) -> bool:
    c = quality.get("raw_sentiment_counts") or {}
    if len(c) < 3:
        return False
    v = list(c.values())
    return min(v) > 0 and max(v) / min(v) < 1.05


# ---------------------------------------------------------------------------
def overview_text(datasets: dict, quality: dict) -> str:
    avail = {k: v for k, v in datasets.items() if v is not None}
    if not avail:
        return "No cleaned dataset could be loaded, so no interpretation is available."
    total = sum(len(v) for v in avail.values())
    parts = []
    sizes = sorted(avail.items(), key=lambda kv: len(kv[1]), reverse=True)
    if len(sizes) == 2:
        (l1, d1), (l2, d2) = sizes
        parts.append(f"The corpus contains {num(total)} cleaned reviews. {l1} reviews make up "
                     f"{pct(len(d1) / total)} of the data ({num(len(d1))}), about "
                     f"{len(d1) / max(len(d2), 1):.1f}× as many as {l2} ({num(len(d2))}).")
    else:
        l1, d1 = sizes[0]
        parts.append(f"Only the {l1} dataset is available ({num(len(d1))} reviews).")
    for lang, df in avail.items():
        sh = sentiment_shares(df)
        top = sh.idxmax()
        dist = (f"Negative {pct(sh['Negative'])}, Neutral {pct(sh['Neutral'])}, "
                f"Positive {pct(sh['Positive'])}")
        if sh.max() - sh.min() < 0.02:
            parts.append(f"In {lang}, the three classes are almost equal in size ({dist}).")
        else:
            parts.append(f"In {lang}, {top} is the largest class ({dist}).")
        if is_balanced(quality.get(lang, {})):
            parts.append(f"The {lang} source file is class-balanced by design (equal counts "
                         f"per class before cleaning), so its proportions reflect how the "
                         f"corpus was sampled rather than natural opinion frequencies.")
        elif sh.max() > 0.6:
            parts.append(f"The {lang} data is strongly imbalanced toward {top}, which makes "
                         f"macro-averaged metrics more informative than accuracy for it.")
    return " ".join(parts)


def sentiment_text(datasets: dict, quality: dict) -> str:
    avail = {k: v for k, v in datasets.items() if v is not None}
    if not avail:
        return "No dataset is loaded."
    comb = pd.concat(avail.values())
    sh = sentiment_shares(comb)
    top = sh.idxmax()
    out = [f"Across both languages the most common category is {top} "
           f"({pct(sh[top])} of {num(len(comb))} reviews)."]
    if len(avail) == 2:
        en, ru = sentiment_shares(avail["English"]), sentiment_shares(avail["Russian"])
        for cls, word in (("Positive", "positive"), ("Negative", "negative"), ("Neutral", "neutral")):
            hi = "English" if en[cls] > ru[cls] else "Russian"
            lo = "Russian" if hi == "English" else "English"
            a, b = (en[cls], ru[cls]) if hi == "English" else (ru[cls], en[cls])
            out.append(f"{hi} has the higher proportion of {word} reviews "
                       f"({pct(a)} vs {pct(b)} in {lo}; a difference of "
                       f"{(a - b) * 100:.1f} percentage points).")
        notes = []
        for lang in avail:
            if is_balanced(quality.get(lang, {})):
                notes.append(f"the {lang} corpus was released as a class-balanced sample")
        if notes:
            out.append("These differences mainly reflect how each dataset was built: "
                       + "; ".join(notes) + ", whereas the other dataset keeps its original "
                       "rating-based distribution. They should not be read as differences "
                       "in how speakers of each language feel about products.")
        if "rating" in avail["English"].columns and avail["English"]["rating"].notna().any():
            out.append("English labels are derived from star ratings (1–2 Negative, 3 Neutral, "
                       "4–5 Positive); the Russian file provides labels directly and has no "
                       "rating column.")
    return " ".join(out)


# ---------------------------------------------------------------------------
def confusion_text(cm: pd.DataFrame) -> str:
    """cm: square DataFrame (index actual, columns predicted)."""
    total = cm.values.sum()
    if total == 0:
        return "The confusion matrix is empty."
    correct = sum(cm.loc[c, c] for c in cm.index)
    off = [(a, p, cm.loc[a, p]) for a in cm.index for p in cm.columns if a != p]
    off.sort(key=lambda t: t[2], reverse=True)
    recalls = {c: cm.loc[c, c] / cm.loc[c].sum() for c in cm.index if cm.loc[c].sum()}
    best_c = max(recalls, key=recalls.get)
    worst_c = min(recalls, key=recalls.get)
    a, p, n = off[0]
    return (f"{num(correct)} of {num(total)} hold-out reviews ({pct(correct / total)}) are on "
            f"the diagonal (correctly classified). The most frequent error is {a} reviews "
            f"predicted as {p} ({num(n)} cases, {pct(n / cm.loc[a].sum())} of all {a} reviews). "
            f"{best_c} is recognised best (recall {pct(recalls[best_c])}) and {worst_c} worst "
            f"(recall {pct(recalls[worst_c])}).")


def model_ranking_text(mc: pd.DataFrame, language: str) -> str:
    d = mc[mc["Language"] == language].sort_values("Macro F1", ascending=False).copy()
    d["Model"] = d["Model"].map(lambda m: config.MODEL_DISPLAY.get(config.RESULT_NAME_TO_KEY.get(m, ""), m))
    if d.empty:
        return f"No evaluation results for {language}."
    b, w = d.iloc[0], d.iloc[-1]
    acc_best = d.sort_values("Accuracy", ascending=False).iloc[0]
    s = (f"For {language}, {b['Model']} has the highest macro F1 ({b['Macro F1']:.3f}) and "
         f"{w['Model']} the lowest ({w['Macro F1']:.3f}).")
    if acc_best["Model"] != b["Model"]:
        s += (f" {acc_best['Model']} has the highest accuracy ({acc_best['Accuracy']:.3f}) "
              f"while ranking lower on macro F1, which indicates it favours the majority class.")
    gap = (d["Accuracy"] - d["Macro F1"]).max()
    if gap > 0.15:
        s += (f" Accuracy exceeds macro F1 by up to {gap:.2f}, so minority classes are "
              f"predicted much less reliably than the majority class.")
    return s


# ---------------------------------------------------------------------------
def similarity_band(score: float) -> tuple[str, str]:
    if score >= 0.6:
        return "High", "The reviews share many weighted terms and use very similar wording."
    if score >= 0.3:
        return "Moderate", "The reviews share several important terms but differ in much of their content."
    if score >= 0.1:
        return "Low", "Only a few weighted terms overlap; the reviews discuss mostly different things."
    if score > 0:
        return "Very low", "Overlap is limited to one or two low-weight terms."
    return "No", "The reviews have no TF-IDF terms in common."


def similarity_summary_text(lang: str, s: dict) -> str:
    return (f"On a random sample of {num(s['sample_size'])} {lang} reviews "
            f"({num(s['pairs'])} pairs) the mean cosine similarity is {s['mean_all']:.3f}; "
            f"{pct(s['share_zero'])} of pairs share no terms at all and only "
            f"{pct(s['share_above_0_5'], 2)} exceed 0.5. Reviews with the same sentiment are "
            f"{'more' if s['mean_same_sentiment'] > s['mean_different_sentiment'] else 'not more'} "
            f"similar on average ({s['mean_same_sentiment']:.3f}) than reviews with different "
            f"sentiment ({s['mean_different_sentiment']:.3f}).")


# ---------------------------------------------------------------------------
def misclassification_reasons(row: pd.Series, language: str) -> list[str]:
    """Evidence-based hints for why a review may have been misclassified."""
    from . import preprocessing

    reasons = []
    actual, pred = row["actual"], row["predicted"]
    tp = str(row.get("terms_toward_predicted") or "").strip()
    ta = str(row.get("terms_toward_actual") or "").strip()
    if tp and tp != "nan":
        reasons.append(f"Terms whose learned weights favour {pred} over {actual}: "
                       f"{', '.join(tp.split('; ')[:5])}.")
    if ta and ta != "nan":
        reasons.append(f"Terms supporting the true label {actual} were outweighed: "
                       f"{', '.join(ta.split('; ')[:5])}.")
    neg = preprocessing.negations_in(row["review_text"], language)
    if neg:
        reasons.append(f"Contains negation ({', '.join(neg)}); a bag-of-words model sees "
                       f"negated words largely independently of what they negate.")
    n_tokens = len(str(row.get("cleaned_text", "")).split())
    if n_tokens <= 5:
        reasons.append(f"Very short after preprocessing ({n_tokens} tokens), leaving little evidence.")
    if "Neutral" in (actual, pred):
        reasons.append("Neutral sits between the two polar classes, so its boundary with "
                       "Positive/Negative is the hardest to learn.")
    r = row.get("rating")
    if pd.notna(r) and language == "English":
        reasons.append(f"Original star rating {int(r)} defines the label; the text tone may not "
                       f"match the rating the reviewer gave.")
    return reasons or ["No single dominant cause could be identified from the model weights."]
