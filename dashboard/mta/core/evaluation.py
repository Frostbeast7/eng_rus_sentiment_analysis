"""Builds the evaluation cache from the *saved* models (no retraining).

The project stores aggregated metrics (results/model_comparison.csv) but not
confusion matrices or per-review predictions. This module reproduces the
notebook's hold-out split (stratified 80/20, random_state=42) on the cleaned
data, runs every saved pipeline on the hold-out reviews and writes:

* holdout_predictions_<language>.csv - actual vs predicted label per model
* confusion_matrices.csv            - long format (language, model, actual, predicted, count)
* per_class_metrics.csv             - precision / recall / F1 / support per class
* metric_verification.csv           - recomputed vs stored metrics
* misclassified_examples.csv        - errors of the best model with the terms
                                      that pushed the decision (linear models)
* evaluation_metadata.json

Recomputed metrics are compared with model_comparison.csv; if they disagree
the metadata records it and the dashboard shows a warning instead of silently
presenting mismatched numbers.
"""
from __future__ import annotations

import gc
import json
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .. import config
from . import datastore

Progress = Callable[[int, str], None]


def _noop(_p: int, _m: str) -> None:
    pass


def holdout_indices(df: pd.DataFrame) -> np.ndarray:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(df))
    _, test_idx = train_test_split(
        idx, test_size=config.SPLIT_TEST_SIZE, random_state=config.SPLIT_RANDOM_STATE,
        stratify=df["sentiment"].values)
    return test_idx


def _metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def _term_contributions(pipeline, texts, actual, predicted, top=6):
    """For linear models: terms whose weight pushed predicted over actual."""
    vec = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("classifier")
    if vec is None or clf is None or not hasattr(clf, "coef_"):
        return [("", "")] * len(texts)
    classes = list(clf.classes_)
    names = vec.get_feature_names_out()
    X = vec.transform(texts)
    out = []
    for i in range(X.shape[0]):
        row = X.getrow(i)
        cols, vals = row.indices, row.data
        if len(cols) == 0:
            out.append(("", ""))
            continue
        diff = clf.coef_[classes.index(predicted[i]), cols] - clf.coef_[classes.index(actual[i]), cols]
        contrib = vals * diff
        order = np.argsort(contrib)
        to_pred = [names[cols[j]] for j in order[::-1][:top] if contrib[j] > 0]
        to_act = [names[cols[j]] for j in order[:top] if contrib[j] < 0]
        out.append(("; ".join(to_pred), "; ".join(to_act)))
    return out


def build(progress: Optional[Progress] = None, languages=config.LANGUAGES,
          models=config.MODEL_KEYS) -> dict:
    import joblib

    progress = progress or _noop
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stored = None
    if config.MODEL_COMPARISON_FILE.exists():
        stored = pd.read_csv(config.MODEL_COMPARISON_FILE)
    best = pd.read_csv(config.BEST_MODELS_FILE) if config.BEST_MODELS_FILE.exists() else None

    cm_rows, cls_rows, ver_rows, mis_rows = [], [], [], []
    meta = {"created": datetime.now().isoformat(timespec="seconds"),
            "split": {"test_size": config.SPLIT_TEST_SIZE,
                      "random_state": config.SPLIT_RANDOM_STATE,
                      "stratify": "sentiment"},
            "languages": {}, "models_missing": []}
    total = len(languages) * len(models)
    step = 0
    for lang in languages:
        st = datastore.FileStatus(lang, config.CLEANED_FILES[lang])
        df = datastore.load_cleaned(lang, st)
        if df is None:
            meta["languages"][lang] = {"error": st.message}
            step += len(models)
            continue
        test_idx = holdout_indices(df)
        test = df.iloc[test_idx]
        X, y = test["cleaned_text"].values, test["sentiment"].values
        pred_df = pd.DataFrame({"doc_index": test_idx, "actual": y})
        if "review_id" in test.columns:
            pred_df.insert(1, "review_id", test["review_id"].values)
        lang_meta = {"holdout_size": int(len(test_idx)), "dataset_size": int(len(df)),
                     "train_size": int(len(df) - len(test_idx)),
                     "holdout_class_counts": pd.Series(y).value_counts().to_dict(),
                     "models": {}}
        best_key = None
        if best is not None:
            r = best[best["Language"] == lang]
            if not r.empty:
                best_key = config.RESULT_NAME_TO_KEY.get(r.iloc[0]["Model"])
        for key in models:
            step += 1
            name = config.MODEL_DISPLAY[key]
            path = config.model_path(lang, key)
            if not path.exists():
                meta["models_missing"].append(path.name)
                continue
            progress(int(100 * (step - 1) / total), f"Loading {lang} {name} ...")
            t0 = time.time()
            pipe = joblib.load(path)
            load_s = time.time() - t0
            progress(int(100 * (step - 0.5) / total), f"Predicting with {lang} {name} ...")
            p = pipe.predict(X)
            pred_df[key] = p
            m = _metrics(y, p)
            info = {"load_seconds": round(load_s, 2),
                    "supports_proba": hasattr(pipe, "predict_proba"),
                    "classifier": type(pipe.named_steps.get("classifier", pipe)).__name__}
            vec = pipe.named_steps.get("tfidf") if hasattr(pipe, "named_steps") else None
            if vec is not None and "vectorizer" not in lang_meta:
                prm = vec.get_params()
                lang_meta["vectorizer"] = {
                    "type": type(vec).__name__,
                    "vocabulary_size": int(len(vec.vocabulary_)),
                    **{k: (list(v) if isinstance(v, tuple) else v) for k, v in prm.items()
                       if k in ("max_features", "min_df", "max_df", "ngram_range",
                                "sublinear_tf", "lowercase")}}
            lang_meta["models"][key] = info

            # verification against stored metrics
            if stored is not None:
                s = stored[(stored["Language"] == lang) &
                           (stored["Model"] == config.MODEL_RESULT_NAME[key])]
                for metric, val in m.items():
                    ref = float(s.iloc[0][metric]) if not s.empty else np.nan
                    ver_rows.append({"language": lang, "model": key, "metric": metric,
                                     "recomputed": val, "stored": ref,
                                     "abs_diff": abs(val - ref) if not np.isnan(ref) else np.nan})
            # confusion matrix
            for a in config.SENTIMENTS:
                for b in config.SENTIMENTS:
                    cm_rows.append({"language": lang, "model": key, "actual": a,
                                    "predicted": b, "count": int(((y == a) & (p == b)).sum())})
            # per-class metrics
            from sklearn.metrics import precision_recall_fscore_support
            pr, rc, f1, sup = precision_recall_fscore_support(
                y, p, labels=list(config.SENTIMENTS), zero_division=0)
            for i, c in enumerate(config.SENTIMENTS):
                cls_rows.append({"language": lang, "model": key, "class": c,
                                 "precision": pr[i], "recall": rc[i], "f1": f1[i],
                                 "support": int(sup[i])})
            # misclassified examples for the best model
            if key == best_key:
                wrong = np.where(p != y)[0]
                margin = np.full(len(wrong), np.nan)
                clf = pipe.named_steps.get("classifier")
                if hasattr(pipe, "decision_function") and len(wrong):
                    dec = pipe.decision_function(X[wrong])
                    classes = list(clf.classes_)
                    pi = [classes.index(v) for v in p[wrong]]
                    ai = [classes.index(v) for v in y[wrong]]
                    margin = dec[np.arange(len(wrong)), pi] - dec[np.arange(len(wrong)), ai]
                elif hasattr(pipe, "predict_proba") and len(wrong):
                    pr_ = pipe.predict_proba(X[wrong])
                    classes = list(clf.classes_)
                    pi = [classes.index(v) for v in p[wrong]]
                    ai = [classes.index(v) for v in y[wrong]]
                    margin = pr_[np.arange(len(wrong)), pi] - pr_[np.arange(len(wrong)), ai]
                err = pd.DataFrame({"pos": wrong, "actual": y[wrong], "predicted": p[wrong],
                                    "margin": margin})
                rng = np.random.default_rng(config.SPLIT_RANDOM_STATE)
                picks = []
                for (_a, _b), g in err.groupby(["actual", "predicted"]):
                    g = g.sort_values("margin", ascending=False)
                    chosen = list(g.index[:2])
                    rest = [i for i in g.index if i not in chosen]
                    if rest:
                        chosen += list(rng.choice(rest, size=min(2, len(rest)), replace=False))
                    for i, ix in enumerate(chosen):
                        picks.append((ix, "most confident error" if i < 2 else "random error"))
                sel = err.loc[[i for i, _ in picks]]
                contrib = _term_contributions(pipe, X[sel["pos"].values],
                                              sel["actual"].values, sel["predicted"].values)
                for (ix, kind), (_, r), (tp, ta) in zip(picks, sel.iterrows(), contrib):
                    row = test.iloc[int(r["pos"])]
                    mis_rows.append({
                        "language": lang, "model": key, "doc_index": int(row["doc_index"]),
                        "actual": r["actual"], "predicted": r["predicted"],
                        "margin": float(r["margin"]), "selection": kind,
                        "rating": row.get("rating", np.nan),
                        "review_text": row["review_text"], "cleaned_text": row["cleaned_text"],
                        "terms_toward_predicted": tp, "terms_toward_actual": ta,
                        "total_errors": int(len(wrong))})
            del pipe
            gc.collect()
        pred_df.to_csv(config.CACHE_DIR / f"holdout_predictions_{lang.lower()}.csv",
                       index=False, encoding="utf-8-sig")
        meta["languages"][lang] = lang_meta

    pd.DataFrame(cm_rows).to_csv(config.CACHE_DIR / "confusion_matrices.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(config.CACHE_DIR / "per_class_metrics.csv", index=False)
    ver = pd.DataFrame(ver_rows)
    ver.to_csv(config.CACHE_DIR / "metric_verification.csv", index=False)
    pd.DataFrame(mis_rows).to_csv(config.CACHE_DIR / "misclassified_examples.csv",
                                  index=False, encoding="utf-8-sig")
    max_diff = float(ver["abs_diff"].max()) if not ver.empty else None
    meta["verification"] = {"max_abs_diff": max_diff,
                            "matches_stored_results": bool(max_diff is not None and max_diff < 1e-9)}
    (config.CACHE_DIR / "evaluation_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8")
    progress(100, "Evaluation cache complete")
    return meta
