#!/usr/bin/env python3
"""Shared cleaning reuse and unsupervised preprocessing pipelines.

Reuses the repository's base cleaning pipeline:
1. ``data/emails.csv`` produced by ``prepare_data.py`` (MIME header stripping,
   HTML-to-text conversion, control-character sanitization, deduplication).
2. ``sanitize_text`` and ``html_to_text`` from ``prepare_data.py`` when cleaning
   arbitrary raw email text at inference time.
3. Lowercasing and English stopword removal using scikit-learn's
   ``ENGLISH_STOP_WORDS`` (consistent with ``explore_data.py`` and
   ``text_utils.py``).

Provides three preprocessing versions so clustering can be evaluated with and
without dimensionality reduction / L2 spherical normalization:
- ``raw_tfidf``       : L2-normalized TF-IDF (10,000 dims, no SVD)
- ``tfidf_svd_50``    : TF-IDF (sublinear TF, min_df=2, max_df=0.95) + TruncatedSVD(50)
- ``tfidf_svd_50_l2`` : TF-IDF + TruncatedSVD(50) + post-SVD L2 Normalizer
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prepare_data import html_to_text, sanitize_text  # noqa: E402

DATA_CSV = PROJECT_ROOT / "data" / "emails.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.20

_TOKEN_RE = re.compile(r"\b[a-z0-9]{2,}\b")
_HTML_TAG_RE = re.compile(r"(?i)<(?:html|body|br|p|div|font|td|tr|table|a|span)\b")

PREPROCESSING_VERSIONS: tuple[str, ...] = (
    "raw_tfidf",
    "tfidf_svd_50",
    "tfidf_svd_50_l2",
)

PREPROCESSING_DESCRIPTIONS: dict[str, str] = {
    "raw_tfidf": "TF-IDF (10k, L2, stopwords removed, no SVD)",
    "tfidf_svd_50": "TF-IDF (20k, sublinear TF, min_df=2) + TruncatedSVD(50)",
    "tfidf_svd_50_l2": "TF-IDF (20k, sublinear TF, min_df=2) + TruncatedSVD(50) + L2 Norm",
}


def base_clean_text(text: str) -> str:
    """Apply shared base cleaning to raw or CSV email text.

    Steps match ``prepare_data.py`` + ``text_utils.py`` conventions:
    - remove control characters via ``prepare_data.sanitize_text``
    - strip HTML tags via ``prepare_data.html_to_text`` when HTML markup is detected
    - lowercase and tokenize words (>= 2 word characters)
    - remove English stopwords (``ENGLISH_STOP_WORDS``)
    """
    cleaned = sanitize_text(str(text or ""))
    if len(_HTML_TAG_RE.findall(cleaned)) >= 3:
        cleaned = html_to_text(cleaned)
    tokens = [
        token
        for token in _TOKEN_RE.findall(cleaned.lower())
        if token not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def format_email_input(text: str, subject: str = "") -> str:
    """Combine optional subject and body into the ``prepare_data.py`` text format."""
    clean_body = sanitize_text(str(text or ""))
    clean_subject = re.sub(r"\s+", " ", sanitize_text(str(subject or ""))).strip()
    if clean_subject:
        return sanitize_text(f"subject: {clean_subject}\n\n{clean_body}")
    return clean_body


def load_dataset(data_csv: Path = DATA_CSV) -> pd.DataFrame:
    """Load the deduplicated SpamAssassin dataset and apply shared base cleaning."""
    if not data_csv.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_csv}. "
            "Run `python download_data.py` then `python prepare_data.py` first."
        )

    df = pd.read_csv(data_csv)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    df["clean_text"] = df["text"].apply(base_clean_text)
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Perform the exact same stratified 80/20 split used by ``train_models.py``."""
    return train_test_split(
        df["clean_text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )


def make_preprocessor(
    version: str,
    n_components: int = 50,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build an unfitted scikit-learn preprocessing pipeline for clustering."""
    if version == "raw_tfidf":
        return Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        max_features=10_000,
                        lowercase=True,
                        stop_words="english",
                        norm="l2",
                    ),
                ),
            ]
        )

    if version == "tfidf_svd_50":
        return Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        max_features=20_000,
                        lowercase=True,
                        stop_words="english",
                        sublinear_tf=True,
                        min_df=2,
                        max_df=0.95,
                        norm="l2",
                    ),
                ),
                (
                    "svd",
                    TruncatedSVD(n_components=n_components, random_state=random_state),
                ),
            ]
        )

    if version == "tfidf_svd_50_l2":
        return Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        max_features=20_000,
                        lowercase=True,
                        stop_words="english",
                        sublinear_tf=True,
                        min_df=2,
                        max_df=0.95,
                        norm="l2",
                    ),
                ),
                (
                    "svd",
                    TruncatedSVD(n_components=n_components, random_state=random_state),
                ),
                ("normalizer", Normalizer(norm="l2", copy=False)),
            ]
        )

    raise ValueError(
        f"Unknown preprocessing version '{version}'. "
        f"Expected one of {PREPROCESSING_VERSIONS}."
    )
