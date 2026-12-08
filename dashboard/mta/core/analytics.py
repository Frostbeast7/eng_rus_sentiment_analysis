"""Text-mining computations over the cleaned datasets.

Results that take more than a moment (word frequencies with surface forms,
corpus TF-IDF, similarity summary) are cached in results/dashboard_cache and
invalidated automatically when the source CSV or model file changes.

TF-IDF always uses the vectorizer *inside the saved language-specific
pipeline* (fitted on that language's training split), so English and Russian
vectors are never mixed.
"""
from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from . import preprocessing

_VECTORIZER_MODEL = "logistic_regression"   # any pipeline works: all share the same TF-IDF settings
_lock = threading.Lock()
_vectorizers: dict = {}
_doc_matrices: dict = {}


# ---------------------------------------------------------------------------
# cache helpers
# ---------------------------------------------------------------------------
def _signature(*paths: Path) -> str:
    parts = []
    for p in paths:
        s = p.stat() if p.exists() else None
        parts.append(f"{p.name}:{s.st_size}:{int(s.st_mtime)}" if s else f"{p.name}:missing")
    return "|".join(parts)


def _cache_paths(name: str):
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return config.CACHE_DIR / f"{name}.csv", config.CACHE_DIR / f"{name}.sig"


def _cached_frame(name: str, sig: str) -> Optional[pd.DataFrame]:
    data, sigf = _cache_paths(name)
    if data.exists() and sigf.exists() and sigf.read_text(encoding="utf-8") == sig:
        return pd.read_csv(data, encoding="utf-8-sig")
    return None


def _store_frame(name: str, sig: str, df: pd.DataFrame) -> None:
    data, sigf = _cache_paths(name)
    df.to_csv(data, index=False, encoding="utf-8-sig")
    sigf.write_text(sig, encoding="utf-8")


# ---------------------------------------------------------------------------
# vectorizer
# ---------------------------------------------------------------------------
def vectorizer(language: str):
    """The fitted TfidfVectorizer from the saved language-specific pipeline."""
    with _lock:
        if language not in _vectorizers:
            import joblib

            path = config.model_path(language, _VECTORIZER_MODEL)
            if not path.exists():
                raise FileNotFoundError(f"Saved model not found: {path.name}")
            pipe = joblib.load(path)
            _vectorizers[language] = pipe.named_steps["tfidf"]
        return _vectorizers[language]


def document_matrix(language: str, df: pd.DataFrame):
    """TF-IDF matrix of all cleaned documents of one language (kept in memory)."""
    key = (language, len(df))
    with _lock:
        cached = _doc_matrices.get(key)
    if cached is not None:
        return cached
    mat = vectorizer(language).transform(df["cleaned_text"].values)
    with _lock:
        _doc_matrices[key] = mat
    return mat


def clear_memory_caches() -> None:
    with _lock:
        _vectorizers.clear()
        _doc_matrices.clear()


# ---------------------------------------------------------------------------
# surface forms: map a stem back to its most frequent original word
# ---------------------------------------------------------------------------
def _surface_forms(df: pd.DataFrame, language: str, stems: set) -> dict:
    counts: dict = defaultdict(Counter)
    for text in df["review_text"].values:
        for w in preprocessing.tokenize(text, language):
            s = preprocessing.stem_word(w, language)
            if s in stems:
                counts[s][w] += 1
    return {s: c.most_common(1)[0][0] for s, c in counts.items() if c}


def _label(term: str, forms: dict) -> str:
    words = [forms.get(t, t) for t in term.split()]
    return " ".join(words)


# ---------------------------------------------------------------------------
# A. Word frequency
# ---------------------------------------------------------------------------
def word_frequency(df: pd.DataFrame, language: str, top: int = 50) -> pd.DataFrame:
    sig = _signature(config.CLEANED_FILES[language]) + f"|top={top}|v2"
    name = f"word_frequency_{language.lower()}"
    cached = _cached_frame(name, sig)
    if cached is not None:
        return cached
    c = Counter()
    doc_freq = Counter()
    for t in df["cleaned_text"].values:
        toks = t.split()
        c.update(toks)
        doc_freq.update(set(toks))
    total = sum(c.values())
    rows = c.most_common(top)
    forms = _surface_forms(df, language, {w for w, _ in rows})
    out = pd.DataFrame({
        "term": [w for w, _ in rows],
        "display": [forms.get(w, w) for w, _ in rows],
        "count": [n for _, n in rows],
        "share_of_tokens": [n / total for _, n in rows],
        "documents": [doc_freq[w] for w, _ in rows],
    })
    out.attrs["total_tokens"] = total
    _store_frame(name, sig, out)
    return out


# ---------------------------------------------------------------------------
# B. TF-IDF
# ---------------------------------------------------------------------------
def tfidf_top_terms(df: pd.DataFrame, language: str, top: int = 50) -> pd.DataFrame:
    """Mean TF-IDF weight of each vocabulary term across all documents."""
    sig = _signature(config.CLEANED_FILES[language],
                     config.model_path(language, _VECTORIZER_MODEL)) + f"|top={top}|v2"
    name = f"tfidf_top_{language.lower()}"
    cached = _cached_frame(name, sig)
    if cached is not None:
        return cached
    vec = vectorizer(language)
    X = document_matrix(language, df)
    mean = np.asarray(X.mean(axis=0)).ravel()
    dfreq = np.asarray((X > 0).sum(axis=0)).ravel()
    order = np.argsort(mean)[::-1][:top]
    names = vec.get_feature_names_out()
    terms = [names[i] for i in order]
    stems = {p for t in terms for p in t.split()}
    forms = _surface_forms(df, language, stems)
    out = pd.DataFrame({
        "term": terms,
        "display": [_label(t, forms) for t in terms],
        "mean_tfidf": mean[order],
        "idf": vec.idf_[order],
        "documents": dfreq[order],
        "ngram": [len(t.split()) for t in terms],
    })
    _store_frame(name, sig, out)
    return out


# ---------------------------------------------------------------------------
# C. Document length
# ---------------------------------------------------------------------------
def length_stats(df: pd.DataFrame) -> dict:
    w = df["word_count"]
    c = df["char_count"]
    return {
        "documents": int(len(df)),
        "mean_words": float(w.mean()), "median_words": float(w.median()),
        "min_words": int(w.min()), "max_words": int(w.max()),
        "p95_words": float(w.quantile(0.95)),
        "mean_chars": float(c.mean()),
        "mean_clean_tokens": float(df["cleaned_text"].str.split().str.len().mean()),
    }


# ---------------------------------------------------------------------------
# D. Document similarity
# ---------------------------------------------------------------------------
def pair_similarity(language: str, text_a: str, text_b: str) -> dict:
    from sklearn.metrics.pairwise import cosine_similarity

    vec = vectorizer(language)
    X = vec.transform([text_a, text_b])
    score = float(cosine_similarity(X[0], X[1])[0, 0])
    names = vec.get_feature_names_out()
    a, b = X[0].toarray().ravel(), X[1].toarray().ravel()
    both = np.where((a > 0) & (b > 0))[0]
    shared = sorted(both, key=lambda i: a[i] * b[i], reverse=True)
    return {"score": score, "shared_terms": [names[i] for i in shared[:12]],
            "terms_a": int((a > 0).sum()), "terms_b": int((b > 0).sum()),
            "empty": bool((a > 0).sum() == 0 or (b > 0).sum() == 0)}


def most_similar(language: str, df: pd.DataFrame, doc_index: int, k: int = 5) -> pd.DataFrame:
    X = document_matrix(language, df)
    q = X[doc_index]
    sims = (X @ q.T).toarray().ravel()   # rows are L2-normalised -> cosine
    sims[doc_index] = -1
    top = np.argsort(sims)[::-1][:k]
    return pd.DataFrame({"doc_index": top, "similarity": sims[top]})


def similarity_summary(df: pd.DataFrame, language: str, sample: int = 3000) -> dict:
    """Average cosine similarity within vs between sentiment classes, on a
    seeded random sample of documents (seed 42)."""
    sig = _signature(config.CLEANED_FILES[language],
                     config.model_path(language, _VECTORIZER_MODEL)) + f"|n={sample}|v1"
    data, sigf = _cache_paths(f"similarity_summary_{language.lower()}")
    js = data.with_suffix(".json")
    if js.exists() and sigf.exists() and sigf.read_text(encoding="utf-8") == sig:
        return json.loads(js.read_text(encoding="utf-8"))
    rng = np.random.default_rng(42)
    n = min(sample, len(df))
    pos = rng.choice(len(df), size=n, replace=False)
    X = document_matrix(language, df)[pos]
    labels = df["sentiment"].values[pos]
    S = (X @ X.T).toarray()
    iu = np.triu_indices(n, k=1)
    sims = S[iu]
    same = labels[iu[0]] == labels[iu[1]]
    per_class = {}
    for c in config.SENTIMENTS:
        m = (labels[iu[0]] == c) & (labels[iu[1]] == c)
        if m.any():
            per_class[c] = float(sims[m].mean())
    out = {"sample_size": int(n), "pairs": int(len(sims)),
           "mean_all": float(sims.mean()), "median_all": float(np.median(sims)),
           "mean_same_sentiment": float(sims[same].mean()),
           "mean_different_sentiment": float(sims[~same].mean()),
           "share_zero": float((sims == 0).mean()),
           "share_above_0_5": float((sims > 0.5).mean()),
           "per_class": per_class}
    js.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sigf.write_text(sig, encoding="utf-8")
    return out


def compute_all(datasets: dict, progress=None) -> dict:
    """Compute every cached analytic for all available languages."""
    out: dict = {}
    steps = [(lang, f) for lang in config.LANGUAGES if datasets.get(lang) is not None
             for f in ("word_frequency", "tfidf", "similarity")]
    for i, (lang, what) in enumerate(steps):
        if progress:
            progress(int(100 * i / max(len(steps), 1)), f"{lang}: {what.replace('_', ' ')}")
        df = datasets[lang]
        try:
            if what == "word_frequency":
                out[("word_frequency", lang)] = word_frequency(df, lang)
            elif what == "tfidf":
                out[("tfidf", lang)] = tfidf_top_terms(df, lang)
            else:
                out[("similarity", lang)] = similarity_summary(df, lang)
        except Exception as exc:
            out[(what, lang)] = exc
    if progress:
        progress(100, "Text analytics ready")
    return out
