"""Central configuration: file locations and fixed project conventions.

Every path points at an existing project output. Nothing here holds
analytical results; values are always read from these files at runtime.
"""
from __future__ import annotations

import os
from pathlib import Path

# The dashboard lives in <project>/dashboard; the project root is its parent.
# Override with the MTA_PROJECT_ROOT environment variable if the folder moves.
PROJECT_ROOT = Path(
    os.environ.get("MTA_PROJECT_ROOT", Path(__file__).resolve().parents[2])
).resolve()

DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "saved_models"
CACHE_DIR = RESULTS_DIR / "dashboard_cache"

CLEANED_FILES = {
    "English": DATA_DIR / "english_cleaned.csv",
    "Russian": DATA_DIR / "russian_cleaned.csv",
}
COMBINED_FILE = DATA_DIR / "combined_cleaned.csv"

# Original (raw) source files, used only for data-quality reconciliation.
RAW_FILES = {
    "English": PROJECT_ROOT / "english_amazon_reviews.csv",
    "Russian": PROJECT_ROOT / "women-clothing-accessories.3-class.balanced.csv",
}
RAW_TEXT_COLUMN = {"English": "review_text", "Russian": "review"}
RAW_SEPARATOR = {"English": ",", "Russian": "\t"}

DATASET_SOURCE = {
    "English": "Amazon product reviews (clothing, shoes & accessories)",
    "Russian": "Women's clothing & accessories reviews (3-class balanced corpus)",
}

MODEL_COMPARISON_FILE = RESULTS_DIR / "model_comparison.csv"
BEST_MODELS_FILE = RESULTS_DIR / "best_models.csv"
DATASET_SUMMARY_FILE = REPORTS_DIR / "dataset_summary.csv"

LANGUAGES = ("English", "Russian")
SENTIMENTS = ("Negative", "Neutral", "Positive")

# Model keys as used in saved_models/<language>_<key>.joblib
MODEL_KEYS = ("naive_bayes", "logistic_regression", "svm", "random_forest")
MODEL_DISPLAY = {
    "naive_bayes": "Multinomial Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "svm": "Linear SVM",
    "random_forest": "Random Forest",
}
# Names used inside results/model_comparison.csv
MODEL_RESULT_NAME = {
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "svm": "SVM",
    "random_forest": "Random Forest",
}
RESULT_NAME_TO_KEY = {v: k for k, v in MODEL_RESULT_NAME.items()}

# Hold-out split used by the project notebook. Reproducing it with the saved
# models yields exactly the metrics stored in results/model_comparison.csv
# (verified by build_cache.py, which records the comparison).
SPLIT_TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

# Columns never shown in the UI (privacy). None of these exist in the current
# files, but they are filtered defensively should a future export add them.
PRIVATE_COLUMN_HINTS = ("reviewer", "user", "author", "profile", "customer_name", "email")


def model_path(language: str, key: str) -> Path:
    return MODELS_DIR / f"{language.lower()}_{key}.joblib"
