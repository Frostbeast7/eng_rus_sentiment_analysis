"""Pre-compute dashboard caches from the existing project outputs.

    python build_cache.py                 # evaluation + text analytics
    python build_cache.py --only analytics
    python build_cache.py --only evaluation
    python build_cache.py --verify-preprocessing

Nothing is retrained: the saved pipelines are only used for prediction on the
reproduced hold-out split. Output goes to results/dashboard_cache/.
"""
from __future__ import annotations

import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def progress(p: int, msg: str) -> None:
    print(f"[{p:3d}%] {msg}", flush=True)


def verify_preprocessing() -> int:
    from mta import config
    from mta.core import datastore, preprocessing

    worst = 1.0
    for lang in config.LANGUAGES:
        st = datastore.FileStatus(lang, config.CLEANED_FILES[lang])
        df = datastore.load_cleaned(lang, st)
        if df is None:
            print(f"{lang}: {st.message}")
            continue
        redo = df["review_text"].map(lambda t: preprocessing.clean_text(t, lang))
        match = float((redo == df["cleaned_text"]).mean())
        worst = min(worst, match)
        print(f"{lang}: {match:.4%} of {len(df):,} rows reproduce stored cleaned_text exactly "
              f"({int((redo != df['cleaned_text']).sum())} differ)")
    return 0 if worst > 0.99 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", choices=["evaluation", "analytics"])
    ap.add_argument("--verify-preprocessing", action="store_true")
    a = ap.parse_args()
    if a.verify_preprocessing:
        return verify_preprocessing()

    from mta import config
    from mta.core import analytics, datastore, evaluation

    t0 = time.time()
    if a.only in (None, "evaluation"):
        print("== Evaluation cache (saved models on reproduced hold-out split)")
        meta = evaluation.build(progress)
        v = meta.get("verification", {})
        print(f"   metrics match results/model_comparison.csv: {v.get('matches_stored_results')} "
              f"(max abs diff {v.get('max_abs_diff')})")
    if a.only in (None, "analytics"):
        print("== Text analytics cache")
        datasets = {}
        for lang in config.LANGUAGES:
            st = datastore.FileStatus(lang, config.CLEANED_FILES[lang])
            datasets[lang] = datastore.load_cleaned(lang, st)
        res = analytics.compute_all(datasets, progress)
        for k, v in res.items():
            if isinstance(v, Exception):
                print(f"   FAILED {k}: {v}")
    print(f"Done in {time.time() - t0:.0f}s -> {config.CACHE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
