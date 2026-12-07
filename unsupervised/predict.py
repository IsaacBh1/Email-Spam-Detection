#!/usr/bin/env python3
"""Deployment inference hook and CLI for the unsupervised spam clustering pipeline.

Designed so Member 3 can import ``predict_email`` directly into the web application:

    from unsupervised.predict import predict_email
    result = predict_email(text="Congratulations! You won a free prize", subject="Winner")
    print(result["label"], result["cluster_id"], result["cluster_label_purity"])

Also runnable from the command line:

    python -m unsupervised.predict "Congratulations! You won a free prize, click here"
    python -m unsupervised.predict --file email.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unsupervised.preprocessing import base_clean_text, format_email_input  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_unsupervised_pipeline.joblib"

_CACHED_BUNDLE: dict | None = None


def load_unsupervised_model(model_path: Path = MODEL_PATH) -> dict:
    """Load and cache the saved unsupervised clustering bundle."""
    global _CACHED_BUNDLE
    if model_path == MODEL_PATH and _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE

    if not model_path.exists():
        raise FileNotFoundError(
            f"Unsupervised model not found at {model_path}. "
            "Run `python -m unsupervised.train_clustering` first."
        )

    bundle = joblib.load(model_path)
    if model_path == MODEL_PATH:
        _CACHED_BUNDLE = bundle
    return bundle


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def predict_email(
    text: str,
    subject: str = "",
    model_bundle: dict | None = None,
    top_terms_n: int = 8,
) -> dict:
    """Classify an email using the fitted clustering pipeline and majority-label map.

    Parameters
    ----------
    text:
        Email body (or full email text if ``subject`` is left empty).
    subject:
        Optional subject line; prepended as ``subject: ...`` to match ``prepare_data.py``.
    model_bundle:
        Optional pre-loaded joblib bundle from ``load_unsupervised_model()``.
    top_terms_n:
        Number of top matching tokens / email TF-IDF terms to include for inspection.

    Returns
    -------
    dict
        JSON-serializable dictionary with ``label`` (``"spam"`` or ``"ham"``),
        ``cluster_id``, ``cluster_label_purity``, ``cluster_spam_share``,
        ``cluster_ham_share``, ``cluster_distances``, ``cluster_affinities``,
        ``cluster_top_terms``, ``matching_cluster_terms``, ``email_top_terms``,
        ``characters``, ``words``, and ``model`` metadata.
    """
    bundle = model_bundle if model_bundle is not None else load_unsupervised_model()

    formatted = format_email_input(text=text, subject=subject)
    cleaned = base_clean_text(formatted)
    if not cleaned:
        raise ValueError("Email text contains no usable tokens after cleaning.")

    preprocessor = bundle["preprocessor"]
    clusterer = bundle["clusterer"]
    cluster_to_label = bundle["cluster_to_label"]
    cluster_stats = bundle["cluster_stats"]
    default_label = bundle.get("default_label", "ham")
    metadata = bundle.get("metadata", {})

    Z = np.asarray(preprocessor.transform([cleaned]), dtype=np.float32)
    cluster_id = int(clusterer.predict(Z)[0])
    distances = np.asarray(clusterer.transform(Z)[0], dtype=float)
    affinities = _softmax(-distances * 4.0)

    label = str(cluster_to_label.get(cluster_id, default_label))
    stats = cluster_stats.get(cluster_id, {})
    cluster_top_terms = list(stats.get("top_terms", []))
    spam_share = float(stats.get("spam_share", 1.0 if label == "spam" else 0.0))
    ham_share = float(1.0 - spam_share)
    purity = float(stats.get("purity", max(spam_share, ham_share)))

    # Inspect which tokens in this email had highest TF-IDF weight and overlap with cluster terms.
    vectorizer = preprocessor.named_steps["vectorizer"]
    tfidf_vec = vectorizer.transform([cleaned])
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    nonzero_idx = tfidf_vec.indices
    nonzero_vals = tfidf_vec.data
    order = np.argsort(nonzero_vals)[::-1]
    email_top_terms = [
        {"token": str(feature_names[nonzero_idx[i]]), "tfidf": round(float(nonzero_vals[i]), 4)}
        for i in order[:top_terms_n]
    ]
    email_token_set = {str(feature_names[i]) for i in nonzero_idx}
    matching_cluster_terms = [t for t in cluster_top_terms if t in email_token_set]

    return {
        "label": label,
        "cluster_id": cluster_id,
        "cluster_label_purity": round(purity, 4),
        "cluster_spam_share": round(spam_share, 4),
        "cluster_ham_share": round(ham_share, 4),
        "cluster_distances": {int(i): round(float(d), 4) for i, d in enumerate(distances)},
        "cluster_affinities": {int(i): round(float(a), 4) for i, a in enumerate(affinities)},
        "cluster_top_terms": cluster_top_terms,
        "matching_cluster_terms": matching_cluster_terms,
        "email_top_terms": email_top_terms,
        "characters": len(formatted),
        "words": len(cleaned.split()),
        "model": {
            "model_name": metadata.get("model_name", "K-Means + TF-IDF + SVD + L2"),
            "algorithm": metadata.get("algorithm", "K-Means"),
            "preprocessing": metadata.get("preprocessing", "tfidf_svd_50_l2"),
            "n_clusters": metadata.get("n_clusters", len(cluster_to_label)),
            "trained_at": metadata.get("trained_at"),
            "test_f1": (metadata.get("test_mapped") or {}).get("f1"),
            "test_accuracy": (metadata.get("test_mapped") or {}).get("accuracy"),
        },
    }


def _read_cli_input(args: argparse.Namespace) -> str:
    if args.file:
        return args.file.read_text(encoding="utf-8", errors="replace")
    if args.text:
        return " ".join(args.text)
    if sys.stdin.isatty():
        print("Paste the email, then press Ctrl-Z (Windows) or Ctrl-D (Unix):")
    return sys.stdin.read()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predict email spam/ham using the unsupervised clustering pipeline."
    )
    parser.add_argument("text", nargs="*", help="Email text (optional if --file/stdin is used)")
    parser.add_argument("-f", "--file", type=Path, help="Read the email from a text file")
    parser.add_argument("-s", "--subject", default="", help="Optional subject line")
    args = parser.parse_args()

    raw = _read_cli_input(args).strip()
    if not raw and not args.subject.strip():
        print("ERROR: empty email.")
        return 1

    try:
        res = predict_email(text=raw, subject=args.subject)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print()
    print(f"Prediction       : {res['label'].upper()}")
    print(f"Assigned cluster : Cluster {res['cluster_id']} (majority={res['label']}, purity={res['cluster_label_purity']:.4f})")
    print(f"Cluster shares   : spam={res['cluster_spam_share']:.4f} | ham={res['cluster_ham_share']:.4f}")
    print(f"Distances        : {res['cluster_distances']}")
    print(f"Cluster terms    : {', '.join(res['cluster_top_terms'][:8])}")
    if res["matching_cluster_terms"]:
        print(f"Matching tokens  : {', '.join(res['matching_cluster_terms'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
