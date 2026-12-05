#!/usr/bin/env python3
"""Shared text-preprocessing helpers.

They live in their own module so that a saved scikit-learn pipeline
(which stores a reference to the stemming analyzer) can be unpickled by
the Streamlit app and by the command-line predictor.
"""

from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_STEMMER = PorterStemmer()
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9$!?']*")


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    """Cache stems because the same words occur in many emails."""
    return _STEMMER.stem(word)


def stemming_analyzer(document: str) -> list[str]:
    """Lowercase, tokenize, remove stopwords and Porter-stem each token.

    Used by experiment E5 (TF-IDF + stemming).
    """
    tokens = _WORD_RE.findall(document.lower())
    return [
        _stem(token)
        for token in tokens
        if len(token) > 1 and token not in ENGLISH_STOP_WORDS
    ]
