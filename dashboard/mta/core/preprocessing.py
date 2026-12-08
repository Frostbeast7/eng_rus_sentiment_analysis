"""Text preprocessing identical to the pipeline that produced ``cleaned_text``.

The saved scikit-learn pipelines contain only ``TfidfVectorizer -> classifier``;
they expect text that has already been cleaned. The notebook that produced the
cleaned data does not contain the cleaning cell, so the steps below were
reconstructed and verified against the stored ``cleaned_text`` column:

* English: 29,981 / 29,989 rows reproduced exactly (99.97 %)
* Russian: 86,104 / 86,119 rows reproduced exactly (99.98 %)

The handful of remaining differences involve e-mail addresses and censored
words (e.g. ``x**y``). Run ``python build_cache.py --verify-preprocessing`` to
re-check the agreement on your machine.

Steps: lowercase -> remove URLs -> keep only the language's alphabet ->
whitespace tokenise -> remove NLTK stopwords (keeping negations) ->
drop 1-character tokens -> Snowball stemming.
"""
from __future__ import annotations

import re
from functools import lru_cache

_URL_RE = re.compile(r"http\S+|www\.\S+")
_NON_ALPHA = {
    "English": re.compile(r"[^a-z\s]"),
    "Russian": re.compile(r"[^а-яё\s]"),
}
# Negation words deliberately kept out of the stopword list during training.
_KEEP_WORDS = {
    "English": {"not", "no", "nor"},
    "Russian": {"не", "нет", "ни", "никогда"},
}
_NEGATIONS = {
    "English": {"not", "no", "nor", "never"},
    "Russian": {"не", "нет", "ни", "никогда"},
}


class PreprocessingUnavailable(RuntimeError):
    """Raised when NLTK resources needed for preprocessing are missing."""


@lru_cache(maxsize=2)
def _resources(language: str):
    try:
        from nltk.corpus import stopwords
        from nltk.stem.snowball import SnowballStemmer

        sw = set(stopwords.words(language.lower())) - _KEEP_WORDS[language]
        stemmer = SnowballStemmer(language.lower())
    except LookupError as exc:  # stopwords corpus not downloaded
        raise PreprocessingUnavailable(
            "NLTK stopwords are not installed. Run once while online:\n"
            "    python -m nltk.downloader stopwords"
        ) from exc
    except ImportError as exc:
        raise PreprocessingUnavailable("The 'nltk' package is not installed.") from exc
    return sw, lru_cache(maxsize=200_000)(stemmer.stem)


def tokenize(text: str, language: str) -> list[str]:
    """Lowercased, alphabet-filtered tokens with stopwords removed (unstemmed)."""
    sw, _ = _resources(language)
    t = _URL_RE.sub("", str(text).lower())
    t = _NON_ALPHA[language].sub(" ", t)
    return [w for w in t.split() if w not in sw and len(w) > 1]


def clean_text(text: str, language: str) -> str:
    """Return the model-ready cleaned string for ``text``."""
    _, stem = _resources(language)
    return " ".join(stem(w) for w in tokenize(text, language))


def stem_word(word: str, language: str) -> str:
    _, stem = _resources(language)
    return stem(word)


def negations_in(text: str, language: str) -> list[str]:
    words = _NON_ALPHA[language].sub(" ", str(text).lower()).split()
    return sorted({w for w in words if w in _NEGATIONS[language]})


def script_profile(text: str) -> dict:
    """Count Latin vs Cyrillic letters (used to warn about language mismatch)."""
    latin = len(re.findall(r"[A-Za-z]", text))
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    return {"latin": latin, "cyrillic": cyrillic}
