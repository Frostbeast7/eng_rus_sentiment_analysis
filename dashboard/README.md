# Multilingual Text Analytics — Desktop Dashboard

An offline PySide6 dashboard for the project **Multilingual Text Analytics and Sentiment
Analysis using English and Russian Customer Reviews**. Every number, chart and prediction
is read or computed from the project's own files. Nothing is hard-coded and nothing is
retrained.

## Running it (offline)

```powershell
cd "C:\Users\Usman\Desktop\text project\dashboard"
C:\Users\Usman\AppData\Local\Programs\Python\Python310\python.exe run_dashboard.py
# optional: start in dark mode
C:\Users\Usman\AppData\Local\Programs\Python\Python310\python.exe run_dashboard.py --dark
```

Use the Python 3.10 interpreter above: it has every package installed, including
scikit-learn 1.2.2, which the models were saved with. The project's `.venv` (Python 3.13)
is empty.

### Setting up on another machine (needs internet once)

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 -m nltk.downloader stopwords
```

After that the dashboard needs no network access.

## Files the dashboard reads

| File | Used for |
|---|---|
| `data/cleaned/english_cleaned.csv`, `russian_cleaned.csv` | All dataset statistics, explorer, text analytics |
| `english_amazon_reviews.csv`, `women-clothing-accessories.3-class.balanced.csv` | Missing / duplicate record reconciliation |
| `results/model_comparison.csv`, `results/best_models.csv` | Model comparison and best model per language |
| `saved_models/<language>_<model>.joblib` | Live prediction, TF-IDF vectorizers, evaluation cache |
| `results/dashboard_cache/*` | Generated caches (see below) |

`saved_models/all_trained_models.joblib` (1 GB) is not needed and is never loaded.

## Caches (`results/dashboard_cache/`)

The project saved aggregate metrics but no confusion matrices or per-review predictions.
`build_cache.py` rebuilds them **from the saved models without retraining**:

```powershell
python build_cache.py                       # everything (~1.5 min)
python build_cache.py --only evaluation     # confusion matrices, per-class metrics, errors
python build_cache.py --only analytics      # word frequencies, TF-IDF, similarity summary
python build_cache.py --verify-preprocessing
```

It reproduces the notebook's hold-out split (stratified 80/20, `random_state=42`), runs all
eight saved pipelines on it, and checks the results against `model_comparison.csv`. On this
project the recomputed metrics match the stored ones exactly (max difference 5.6e-17). The
check is saved in `metric_verification.csv` and shown on the Model Evaluation page. You can
also generate the evaluation cache from inside the app. The text-analytics caches rebuild
themselves when a source file changes.

## Important methodological notes (shown in the app)

* **Validation vs test.** The only held-out set is the 20% split used to choose the best
  model (macro F1). The dashboard labels all metrics as *validation (hold-out)* performance,
  and says that no separate final test set exists in the project outputs.
* **Preprocessing for prediction.** The saved pipelines contain only
  `TfidfVectorizer → classifier`, and the notebook's cleaning cell isn't in the repository.
  `mta/core/preprocessing.py` rebuilds that cleaning step and was checked against the stored
  `cleaned_text`. It reproduces 99.97% (English) and 99.98% (Russian) of rows exactly. The
  steps are: lowercase, remove URLs, keep only the language's alphabet, remove NLTK stopwords
  (keeping the negations *not/no/nor* and *не/нет/ни/никогда*), drop 1-letter tokens, then
  apply Snowball stemming.
* **Confidence.** Probabilities are shown only for models with `predict_proba` (Naive Bayes,
  Logistic Regression, Random Forest). For Linear SVM the app says probabilities are
  unavailable and shows its raw decision scores, clearly labelled.
* **No translation.** English text goes to English models and Russian text to Russian models.
  If the text looks like the other language, you get a warning or an error.
* **Similarity** uses the TF-IDF vectorizer stored inside the selected language's saved
  pipeline. English and Russian vectors are never compared with each other.

## Code structure

```
dashboard/
├── run_dashboard.py          entry point
├── build_cache.py            command-line cache builder / verifier
└── mta/
    ├── config.py             paths and project conventions
    ├── core/                 Qt-free logic
    │   ├── datastore.py      loading CSVs, file status, data-quality reconciliation
    │   ├── preprocessing.py  training-identical text cleaning
    │   ├── analytics.py      word frequency, TF-IDF, lengths, cosine similarity
    │   ├── evaluation.py     hold-out reproduction, confusion matrices, error examples
    │   ├── models.py         lazy model loading and prediction
    │   └── insights.py       interpretations generated from computed results
    └── ui/
        ├── theme.py          light/dark tokens + stylesheet
        ├── charts.py         theme-aware Matplotlib charts with hover tooltips
        ├── icons.py          offline SVG icons
        ├── state.py          shared state, background loading
        ├── workers.py        thread-pool helpers
        ├── sidebar.py, header.py, main_window.py
        ├── widgets/          cards, KPI tiles, banners, badges, table model
        └── pages/            one module per page (8 pages)
```

## Colour palette

The interface colours follow the project brief. The chart colours were checked for
colour-blind separation in both themes:

* Languages: English indigo `#4F46E5`, Russian orange `#F47230`.
* Sentiment (diverging): Negative red, Neutral gray, Positive blue. Positive is blue rather
  than green so that red/green colour-blind readers can tell it from Negative.
* Models: blue, aqua, violet, amber, always in the same order.

Every chart also has a legend or direct labels, and a hover tooltip with the exact values.
