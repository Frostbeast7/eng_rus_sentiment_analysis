"""Loading saved language-specific pipelines and running predictions."""
from __future__ import annotations

import gc
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from .. import config
from . import preprocessing


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Prediction:
    language: str
    model_key: str
    text: str
    cleaned: str
    label: str
    timestamp: datetime
    probabilities: Optional[dict] = None       # only for models with predict_proba
    decision_scores: Optional[dict] = None     # LinearSVC margins (not probabilities)
    warnings: list = field(default_factory=list)

    @property
    def model_name(self) -> str:
        return config.MODEL_DISPLAY[self.model_key]


class ModelService:
    """Thread-safe lazy cache of saved pipelines.

    Random Forest files are very large (up to ~800 MB), so at most one of
    them is kept in memory at a time.
    """

    _LARGE = {"random_forest"}

    def __init__(self) -> None:
        self._cache: dict = {}
        self._lock = threading.Lock()

    def is_loaded(self, language: str, key: str) -> bool:
        return (language, key) in self._cache

    def file_size_mb(self, language: str, key: str) -> Optional[float]:
        p = config.model_path(language, key)
        return p.stat().st_size / 1e6 if p.exists() else None

    def get(self, language: str, key: str):
        with self._lock:
            if (language, key) in self._cache:
                return self._cache[(language, key)]
            path = config.model_path(language, key)
            if not path.exists():
                raise ModelUnavailable(
                    f"The {language} {config.MODEL_DISPLAY[key]} model was not found:\n{path}")
            if key in self._LARGE:
                for k in [k for k in self._cache if k[1] in self._LARGE]:
                    del self._cache[k]
                gc.collect()
            import joblib

            try:
                pipe = joblib.load(path)
            except MemoryError as exc:
                raise ModelUnavailable(
                    f"Not enough memory to load {path.name}. Close other applications "
                    "or choose a smaller model.") from exc
            except Exception as exc:
                raise ModelUnavailable(f"Could not load {path.name}: {exc}") from exc
            self._cache[(language, key)] = pipe
            return pipe

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
        gc.collect()

    def predict(self, language: str, key: str, text: str) -> Prediction:
        if language not in config.LANGUAGES:
            raise ModelUnavailable(f"Unsupported language: {language}")
        text = text.strip()
        if not text:
            raise ValueError("Please enter a review to analyse.")
        cleaned = preprocessing.clean_text(text, language)
        if not cleaned:
            prof = preprocessing.script_profile(text)
            other = {"English": ("cyrillic", "Russian"), "Russian": ("latin", "English")}[language]
            if prof[other[0]] > 0:
                raise ValueError(
                    f"The text appears to be written in {other[1]}, but the {language} model is "
                    f"selected. Reviews are not translated automatically - please switch the "
                    f"language to {other[1]}.")
            raise ValueError(
                f"No {language} words remain after preprocessing (stopword removal and "
                f"alphabet filtering), so the model has nothing to classify. "
                f"Please enter a longer {language} review.")
        warnings = []
        prof = preprocessing.script_profile(text)
        letters = prof["latin"] + prof["cyrillic"]
        if letters:
            if language == "English" and prof["cyrillic"] / letters > 0.5:
                warnings.append("The text appears to be written in Cyrillic but the English "
                                "model is selected. No translation is performed; Cyrillic "
                                "characters are ignored by the English pipeline.")
            if language == "Russian" and prof["latin"] / letters > 0.5:
                warnings.append("The text appears to be written in Latin script but the Russian "
                                "model is selected. No translation is performed; Latin "
                                "characters are ignored by the Russian pipeline.")
        pipe = self.get(language, key)
        vec = pipe.named_steps.get("tfidf")
        if vec is not None and vec.transform([cleaned]).nnz == 0:
            warnings.append("None of the review's terms appear in the model's vocabulary, "
                            "so the prediction reflects only the model's default bias.")
        label = str(pipe.predict([cleaned])[0])
        classes = [str(c) for c in pipe.classes_]
        probs = scores = None
        if hasattr(pipe, "predict_proba"):
            p = pipe.predict_proba([cleaned])[0]
            probs = {c: float(v) for c, v in zip(classes, p)}
        elif hasattr(pipe, "decision_function"):
            d = np.atleast_1d(pipe.decision_function([cleaned])[0])
            scores = {c: float(v) for c, v in zip(classes, d)}
        return Prediction(language, key, text, cleaned, label, datetime.now(),
                          probs, scores, warnings)
