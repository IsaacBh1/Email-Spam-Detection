#!/usr/bin/env python3
"""Small Flask API that serves the HTML/CSS/JS spam detector.

The trained model is a scikit-learn pipeline stored as a .joblib file, which a
browser cannot load on its own. This server loads it once and exposes a JSON
prediction endpoint for the static frontend in ``webapp/static``.

Run with:
    python webapp/server.py
    python webapp/server.py --port 5055 --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

MAX_CHARS = 200_000
TOP_TOKENS = 8

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")

_model = None
_metrics = None


def load_model():
    """Load the pipeline lazily so the server can explain a missing model."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run train_models.py first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def load_metrics() -> dict | None:
    global _metrics
    if _metrics is None and METRICS_PATH.exists():
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return _metrics


def get_feature_weights(model):
    """Return (vectorizer, weights); positive weights push towards SPAM."""
    vectorizer = model.named_steps.get("vectorizer")
    classifier = model.named_steps.get("classifier")
    if vectorizer is None or classifier is None:
        return None, None

    classes = [str(c) for c in classifier.classes_]
    if "spam" not in classes or "ham" not in classes:
        return vectorizer, None
    spam_index = classes.index("spam")
    ham_index = classes.index("ham")

    if hasattr(classifier, "feature_log_prob_"):
        weights = (
            classifier.feature_log_prob_[spam_index]
            - classifier.feature_log_prob_[ham_index]
        )
    elif hasattr(classifier, "coef_"):
        coefficients = classifier.coef_
        weights = (
            coefficients[0]
            if coefficients.shape[0] == 1
            else coefficients[spam_index] - coefficients[ham_index]
        )
    else:
        return vectorizer, None
    return vectorizer, np.asarray(weights)


def explain_text(text: str, model, top_n: int = TOP_TOKENS):
    """Return (spam_tokens, ham_tokens) actually present in this email."""
    vectorizer, weights = get_feature_weights(model)
    if vectorizer is None or weights is None:
        return [], []

    matrix = vectorizer.transform([text])
    names = np.asarray(vectorizer.get_feature_names_out())
    present = [(str(names[i]), float(weights[i])) for i in matrix.indices]
    spam_terms = sorted((p for p in present if p[1] > 0), key=lambda p: -p[1])[:top_n]
    ham_terms = sorted((p for p in present if p[1] < 0), key=lambda p: p[1])[:top_n]
    return (
        [{"token": token, "weight": round(weight, 4)} for token, weight in spam_terms],
        [{"token": token, "weight": round(weight, 4)} for token, weight in ham_terms],
    )


def classify(subject: str, body: str) -> dict:
    model = load_model()
    text = body.strip()
    subject = subject.strip()
    if subject:
        text = f"subject: {subject}\n\n{text}"
    if not text.strip():
        raise ValueError("Email text is empty.")

    # The vectorizer sees the same text the training pipeline expects.
    scores = model.predict_proba([text])[0]
    classes = [str(c) for c in model.classes_]
    probabilities = {label: float(p) for label, p in zip(classes, scores)}
    label = classes[int(np.argmax(scores))]

    spam_terms, ham_terms = explain_text(text, model)
    return {
        "label": "spam" if label == "spam" else "ham",
        "spam_probability": probabilities.get("spam", 0.0),
        "ham_probability": probabilities.get("ham", 0.0),
        "spam_tokens": spam_terms,
        "ham_tokens": ham_terms,
        "characters": len(text),
        "words": len(text.split()),
        "model": get_model_summary(),
    }


def get_model_summary() -> dict:
    metrics = load_metrics() or {}
    return {
        "model_name": metrics.get("model_name", "TF-IDF + MultinomialNB"),
        "algorithm": metrics.get("algorithm", "Multinomial NB"),
        "features": metrics.get("features", "TF-IDF"),
        "trained_at": metrics.get("trained_at"),
        "dataset_size": metrics.get("dataset_size"),
        "test_f1": (metrics.get("test") or {}).get("f1"),
        "test_accuracy": (metrics.get("test") or {}).get("accuracy"),
        "cv_f1": (metrics.get("cv") or {}).get("f1"),
        "roc_auc": (metrics.get("test") or {}).get("roc_auc"),
    }


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_ready": MODEL_PATH.exists(),
            "time": datetime.now().isoformat(timespec="seconds"),
        }
    )


@app.get("/api/model")
def model_info():
    return jsonify(get_model_summary())


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    subject = str(payload.get("subject", ""))
    body = str(payload.get("body", ""))

    if not body.strip() and not subject.strip():
        return jsonify({"error": "Please paste an email first."}), 400
    if len(subject) + len(body) > MAX_CHARS:
        return (
            jsonify({"error": f"Email is too long (limit {MAX_CHARS:,} characters)."}),
            413,
        )

    try:
        return jsonify(classify(subject, body))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the spam detector web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=5000, help="Port")
    parser.add_argument("--debug", action="store_true", help="Flask debug mode")
    args = parser.parse_args()

    print(f"Email Spam Detector running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
