"""Loading of every project output the dashboard displays.

All functions are Qt-free so they can be reused by the command-line cache
builder. Missing or unreadable files are recorded in ``FileStatus`` objects
instead of raising, so the UI can degrade gracefully.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Optional

import pandas as pd

from .. import config


@dataclass
class FileStatus:
    label: str
    path: Path
    ok: bool = False
    message: str = ""
    rows: Optional[int] = None


@dataclass
class DataBundle:
    """Everything loaded from disk for one refresh of the dashboard."""

    datasets: dict = field(default_factory=dict)       # language -> DataFrame
    model_comparison: Optional[pd.DataFrame] = None
    best_models: Optional[pd.DataFrame] = None
    dataset_summary: Optional[pd.DataFrame] = None
    quality: dict = field(default_factory=dict)         # language -> dict
    evaluation: dict = field(default_factory=dict)      # see load_evaluation_cache
    statuses: list = field(default_factory=list)

    # ---- convenience -------------------------------------------------
    @cached_property
    def combined(self) -> pd.DataFrame:
        frames = [df for df in self.datasets.values() if df is not None]
        if not frames:
            return pd.DataFrame(columns=["language", "sentiment", "review_text"])
        return pd.concat(frames, ignore_index=True)

    def has(self, language: str) -> bool:
        return self.datasets.get(language) is not None

    @property
    def missing(self) -> list:
        return [s for s in self.statuses if not s.ok]

    def best_model_key(self, language: str) -> Optional[str]:
        if self.best_models is None:
            return None
        row = self.best_models[self.best_models["Language"] == language]
        if row.empty:
            return None
        return config.RESULT_NAME_TO_KEY.get(row.iloc[0]["Model"])


# ---------------------------------------------------------------------------
# Cleaned datasets
# ---------------------------------------------------------------------------
def _drop_private(df: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in df.columns
            if not any(h in c.lower() for h in config.PRIVATE_COLUMN_HINTS)]
    return df[keep]


def load_cleaned(language: str, status: FileStatus) -> Optional[pd.DataFrame]:
    path = config.CLEANED_FILES[language]
    try:
        if path.exists():
            df = pd.read_csv(path, encoding="utf-8-sig",
                             dtype={"product_id": "string", "review_id": "string"})
        elif config.COMBINED_FILE.exists():
            df = pd.read_csv(config.COMBINED_FILE, encoding="utf-8-sig",
                             dtype={"product_id": "string", "review_id": "string"})
            df = df[df["language"] == language].reset_index(drop=True)
            status.path = config.COMBINED_FILE
        else:
            status.message = "File not found"
            return None
    except Exception as exc:  # pragma: no cover - surfaced to UI
        status.message = f"Could not read file: {exc}"
        return None

    required = {"review_text", "sentiment", "cleaned_text"}
    if not required.issubset(df.columns):
        status.message = f"Missing columns: {sorted(required - set(df.columns))}"
        return None

    df = _drop_private(df)
    df["language"] = language
    df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
    df["review_text"] = df["review_text"].fillna("").astype(str)
    # Position inside the language file: used as a stable document number and
    # to align with the hold-out predictions produced by build_cache.py.
    df["doc_index"] = range(len(df))
    if "review_date" in df.columns:
        df["review_date_parsed"] = pd.to_datetime(
            df["review_date"], format="%m %d, %Y", errors="coerce")
    df["word_count"] = df["review_text"].str.split().str.len().fillna(0).astype(int)
    df["char_count"] = df["review_text"].str.len().astype(int)
    status.ok = True
    status.rows = len(df)
    return df


# ---------------------------------------------------------------------------
# Raw-file reconciliation (missing values / duplicates removed)
# ---------------------------------------------------------------------------
def compute_quality(language: str, cleaned: Optional[pd.DataFrame]) -> dict:
    """Reconcile the raw source file with the cleaned file.

    Mirrors the notebook's loading logic (drop missing text/sentiment, drop
    blank text) followed by duplicate-text removal. Rows that disappear after
    that are rows whose text became empty during cleaning.
    """
    q: dict = {"language": language, "raw_available": False}
    raw_path = config.RAW_FILES[language]
    if cleaned is not None:
        q["final_rows"] = len(cleaned)
        q["cleaned_missing"] = {c: int(v) for c, v in cleaned.isna().sum().items()
                                if c not in ("review_date_parsed",)}
        q["cleaned_duplicate_text"] = int(cleaned["review_text"].duplicated().sum())
    if not raw_path.exists():
        return q
    try:
        raw = pd.read_csv(raw_path, sep=config.RAW_SEPARATOR[language],
                          encoding="utf-8-sig")
    except Exception as exc:
        q["raw_error"] = str(exc)
        return q
    raw.columns = raw.columns.str.strip().str.lower()
    text_col = config.RAW_TEXT_COLUMN[language]
    q["raw_available"] = True
    q["raw_file"] = raw_path.name
    q["raw_rows"] = len(raw)
    q["raw_columns"] = list(raw.columns)
    q["raw_sentiment_counts"] = (raw["sentiment"].astype(str).str.strip().str.lower()
                                 .value_counts().to_dict())
    missing_mask = raw[[text_col, "sentiment"]].isna().any(axis=1)
    text = raw[text_col].astype("string")
    blank_mask = ~missing_mask & text.fillna("").str.strip().eq("")
    q["missing_rows"] = int(missing_mask.sum())
    q["blank_rows"] = int(blank_mask.sum())
    valid = raw[~missing_mask & ~blank_mask]
    dedup = valid.drop_duplicates(subset=[text_col])
    q["duplicates_removed"] = int(len(valid) - len(dedup))
    if cleaned is not None:
        q["empty_after_cleaning"] = int(len(dedup) - len(cleaned))
    return q


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------
def _read_csv(path: Path, label: str, statuses: list) -> Optional[pd.DataFrame]:
    st = FileStatus(label, path)
    statuses.append(st)
    if not path.exists():
        st.message = "File not found"
        return None
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
        st.ok, st.rows = True, len(df)
        return df
    except Exception as exc:
        st.message = f"Could not read file: {exc}"
        return None


def load_evaluation_cache(statuses: Optional[list] = None) -> dict:
    """Outputs written by build_cache.py (hold-out predictions & matrices)."""
    out: dict = {}
    d = config.CACHE_DIR
    meta = d / "evaluation_metadata.json"
    st = FileStatus("Evaluation cache (confusion matrices)", meta)
    if statuses is not None:
        statuses.append(st)
    if not meta.exists():
        st.message = "Not generated yet - run build_cache.py or use Model Evaluation page"
        return out
    try:
        out["metadata"] = json.loads(meta.read_text(encoding="utf-8"))
        for name in ("confusion_matrices", "per_class_metrics", "metric_verification",
                     "misclassified_examples"):
            p = d / f"{name}.csv"
            if p.exists():
                out[name] = pd.read_csv(p, encoding="utf-8-sig")
        for lang in config.LANGUAGES:
            p = d / f"holdout_predictions_{lang.lower()}.csv"
            if p.exists():
                out[f"predictions_{lang}"] = pd.read_csv(p, encoding="utf-8-sig")
        st.ok = True
    except Exception as exc:
        st.message = f"Could not read cache: {exc}"
    return out


def load_all() -> DataBundle:
    b = DataBundle()
    for lang in config.LANGUAGES:
        st = FileStatus(f"{lang} cleaned dataset", config.CLEANED_FILES[lang])
        b.statuses.append(st)
        b.datasets[lang] = load_cleaned(lang, st)
    b.model_comparison = _read_csv(config.MODEL_COMPARISON_FILE, "Model comparison", b.statuses)
    b.best_models = _read_csv(config.BEST_MODELS_FILE, "Best models", b.statuses)
    b.dataset_summary = _read_csv(config.DATASET_SUMMARY_FILE, "Dataset summary", b.statuses)
    for lang in config.LANGUAGES:
        b.quality[lang] = compute_quality(lang, b.datasets[lang])
    for lang in config.LANGUAGES:
        for key in config.MODEL_KEYS:
            p = config.model_path(lang, key)
            st = FileStatus(f"{lang} {config.MODEL_DISPLAY[key]} model", p)
            st.ok = p.exists()
            st.message = "" if st.ok else "File not found"
            b.statuses.append(st)
    b.evaluation = load_evaluation_cache(b.statuses)
    return b
