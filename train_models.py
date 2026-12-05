#!/usr/bin/env python3
"""Train, tune, compare, evaluate and save all models.

Supervised learning
-------------------
E1  CountVectorizer + MultinomialNB
E2  TF-IDF + MultinomialNB
E3  TF-IDF + stopwords + MultinomialNB
E4  TF-IDF + unigrams & bigrams + MultinomialNB
E5  TF-IDF + Porter stemming + MultinomialNB
E6  TF-IDF + BernoulliNB
E7  TF-IDF + Logistic Regression
E3-tuned  TF-IDF + stopwords + MultinomialNB with the best alpha from a sweep

Unsupervised learning
---------------------
K-Means with K = 2, 3, 4 (TF-IDF features), evaluated with inertia,
silhouette score, Adjusted Rand Index, Normalized Mutual Information
and cluster purity. K = 2..8 is used for the elbow plot.

Model selection
---------------
Every candidate is scored with 5-fold stratified cross-validation on the
TRAINING split only. The best Naive Bayes variant (by mean CV F1) is refit on
the full training split and evaluated ONCE on the untouched test split.

Outputs
-------
reports/supervised_results.csv
reports/alpha_sweep.csv
reports/kmeans_results.csv
reports/results_summary.md
reports/model_comparison.png
reports/alpha_sweep.png
reports/confusion_matrix.png
reports/top_features.png
reports/kmeans_elbow.png
reports/kmeans_clusters.png
reports/kmeans_cluster_terms.txt
models/spam_classifier.joblib
models/metrics.json
models/best_model_info.txt

Usage:
    python train_models.py
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline

from text_utils import stemming_analyzer

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "emails.csv"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "spam_classifier.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
POS_LABEL = "spam"
ALPHAS = [0.1, 0.5, 1.0, 2.0]

COLORS = {"ham": "#2ca02c", "spam": "#d62728"}

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc")


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
def tfidf_nb_pipeline(**tfidf_kwargs) -> Pipeline:
    """TF-IDF + Multinomial Naive Bayes pipeline factory."""
    classifier_kwargs = tfidf_kwargs.pop("classifier_kwargs", {})
    return Pipeline(
        [
            ("vectorizer", TfidfVectorizer(**tfidf_kwargs)),
            ("classifier", MultinomialNB(**classifier_kwargs)),
        ]
    )


def make_experiments() -> list[dict[str, object]]:
    return [
        {
            "experiment": "E1 CountVectorizer + MultinomialNB",
            "algorithm": "Multinomial NB",
            "features": "CountVectorizer (20k)",
            "pipeline": Pipeline(
                [
                    ("vectorizer", CountVectorizer(max_features=20_000)),
                    ("classifier", MultinomialNB(alpha=1.0)),
                ]
            ),
        },
        {
            "experiment": "E2 TF-IDF + MultinomialNB",
            "algorithm": "Multinomial NB",
            "features": "TF-IDF (20k)",
            "pipeline": tfidf_nb_pipeline(max_features=20_000),
        },
        {
            "experiment": "E3 TF-IDF + stopwords + MultinomialNB",
            "algorithm": "Multinomial NB",
            "features": "TF-IDF (20k) + stopwords",
            "pipeline": tfidf_nb_pipeline(max_features=20_000, stop_words="english"),
        },
        {
            "experiment": "E4 TF-IDF + unigrams+bigrams + MultinomialNB",
            "algorithm": "Multinomial NB",
            "features": "TF-IDF (30k, 1-2 grams) + stopwords",
            "pipeline": tfidf_nb_pipeline(
                max_features=30_000, stop_words="english", ngram_range=(1, 2)
            ),
        },
        {
            "experiment": "E5 TF-IDF + stemming + MultinomialNB",
            "algorithm": "Multinomial NB",
            "features": "TF-IDF (20k) + stopwords + Porter stemming",
            "pipeline": Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(max_features=20_000, analyzer=stemming_analyzer)),
                    ("classifier", MultinomialNB(alpha=1.0)),
                ]
            ),
        },
        {
            "experiment": "E6 TF-IDF + BernoulliNB",
            "algorithm": "Bernoulli NB",
            "features": "TF-IDF (20k) + stopwords, binarized",
            "pipeline": Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(max_features=20_000, stop_words="english")),
                    ("classifier", BernoulliNB(alpha=1.0)),
                ]
            ),
        },
        {
            "experiment": "E7 TF-IDF + LogisticRegression",
            "algorithm": "Logistic Regression",
            "features": "TF-IDF (20k) + stopwords",
            "pipeline": Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(max_features=20_000, stop_words="english")),
                    (
                        "classifier",
                        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                    ),
                ]
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def roc_auc_spam(y_true: pd.Series, spam_probabilities: np.ndarray) -> float:
    """ROC-AUC with spam as the positive class.

    The labels are converted to 0/1 explicitly so the function works with any
    scikit-learn version (recent versions removed the ``pos_label`` argument
    from ``roc_auc_score``).
    """
    binary_truth = (pd.Series(y_true).astype(str) == POS_LABEL).to_numpy(dtype=int)
    return float(roc_auc_score(binary_truth, spam_probabilities))


def cross_validate_config(pipeline: Pipeline, X_train: pd.Series, y_train: pd.Series) -> dict[str, float]:
    """5-fold stratified CV on the training split (no test leakage).

    The metrics are computed fold by fold with plain scikit-learn functions
    (instead of cross_validate scorers) so the procedure is explicit and easy
    to explain during the defense.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_scores: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    fit_seconds = 0.0

    for train_index, valid_index in cv.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_index]
        X_fold_valid = X_train.iloc[valid_index]
        y_fold_train = y_train.iloc[train_index]
        y_fold_valid = y_train.iloc[valid_index]

        estimator = clone(pipeline)
        start = time.perf_counter()
        estimator.fit(X_fold_train, y_fold_train)
        fit_seconds += time.perf_counter() - start

        predictions = estimator.predict(X_fold_valid)
        spam_column = list(estimator.classes_).index(POS_LABEL)
        probabilities = estimator.predict_proba(X_fold_valid)[:, spam_column]

        fold_scores["accuracy"].append(float(accuracy_score(y_fold_valid, predictions)))
        fold_scores["precision"].append(
            float(precision_score(y_fold_valid, predictions, pos_label=POS_LABEL, zero_division=0))
        )
        fold_scores["recall"].append(
            float(recall_score(y_fold_valid, predictions, pos_label=POS_LABEL, zero_division=0))
        )
        fold_scores["f1"].append(
            float(f1_score(y_fold_valid, predictions, pos_label=POS_LABEL, zero_division=0))
        )
        fold_scores["roc_auc"].append(roc_auc_spam(y_fold_valid, probabilities))

    result: dict[str, float] = {}
    for metric, values in fold_scores.items():
        result[f"cv_{metric}_mean"] = float(np.mean(values))
        result[f"cv_{metric}_std"] = float(np.std(values))
    result["cv_fit_seconds"] = float(fit_seconds)
    return result


def evaluate_on_test(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict[str, float]:
    """Compute the final metrics of an already fitted pipeline."""
    predictions = pipeline.predict(X_test)
    spam_index = list(pipeline.classes_).index(POS_LABEL)
    probabilities = pipeline.predict_proba(X_test)[:, spam_index]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label=POS_LABEL, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, pos_label=POS_LABEL, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, pos_label=POS_LABEL, zero_division=0)),
        "roc_auc": roc_auc_spam(y_test, probabilities),
    }


def fit_and_evaluate(
    experiment: dict[str, object],
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, object], Pipeline]:
    pipeline = experiment["pipeline"]  # type: ignore[assignment]
    cv_scores = cross_validate_config(pipeline, X_train, y_train)

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    test_scores = evaluate_on_test(pipeline, X_test, y_test)
    row: dict[str, object] = {
        "experiment": experiment["experiment"],
        "algorithm": experiment["algorithm"],
        "features": experiment["features"],
        **cv_scores,
        **{f"test_{key}": value for key, value in test_scores.items()},
        "fit_seconds": float(fit_seconds),
    }
    return row, pipeline


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_model_comparison(results: pd.DataFrame, path: Path) -> None:
    plot_df = results.set_index("experiment")[["cv_f1_mean", "test_f1"]]
    figure_height = max(5.0, 0.55 * len(plot_df) + 2.0)
    fig, ax = plt.subplots(figsize=(10, figure_height))
    y = np.arange(len(plot_df))
    ax.barh(y + 0.20, plot_df["cv_f1_mean"], height=0.38, label="CV F1 (training split)", color="#4c72b0")
    ax.barh(y - 0.20, plot_df["test_f1"], height=0.38, label="Test F1 (hold-out)", color="#dd8452")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("F1 score (positive class = spam)")
    ax.set_title("Supervised model comparison")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_alpha_sweep(sweep: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(
        sweep["alpha"],
        sweep["cv_f1_mean"],
        yerr=sweep["cv_f1_std"],
        marker="o",
        capsize=5,
        linewidth=2,
        label="CV F1 (training split)",
    )
    ax.plot(sweep["alpha"], sweep["test_f1"], marker="s", linestyle="--", label="Test F1 (hold-out)")
    ax.set_xscale("log")
    ax.set_xticks(sweep["alpha"])
    ax.set_xticklabels([f"{a:g}" for a in sweep["alpha"]])
    ax.set_xlabel("MultinomialNB alpha (Laplace smoothing)")
    ax.set_ylabel("F1 score (spam)")
    ax.set_title("Effect of the smoothing parameter alpha")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(model: Pipeline, X_test: pd.Series, y_test: pd.Series, path: Path) -> np.ndarray:
    predictions = model.predict(X_test)
    labels = ["ham", "spam"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix - selected model")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return matrix


def plot_top_features(model: Pipeline, path: Path, top_n: int = 15) -> None:
    """Show the words that push the model most strongly towards spam / ham."""
    vectorizer = model.named_steps["vectorizer"]
    classifier = model.named_steps["classifier"]
    names = np.asarray(vectorizer.get_feature_names_out())
    classes = [str(c) for c in classifier.classes_]
    if POS_LABEL not in classes or "ham" not in classes:
        return

    spam_index = classes.index(POS_LABEL)
    ham_index = classes.index("ham")
    if hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[spam_index] - classifier.feature_log_prob_[ham_index]
    elif hasattr(classifier, "coef_"):
        coefficients = classifier.coef_
        weights = (
            coefficients[0]
            if coefficients.shape[0] == 1
            else coefficients[spam_index] - coefficients[ham_index]
        )
    else:
        return

    order = np.argsort(weights)
    ham_indices = order[:top_n]
    spam_indices = order[::-1][:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].barh(names[ham_indices], weights[ham_indices], color=COLORS["ham"], alpha=0.85)
    axes[0].set_title("Top HAM-indicating words")
    axes[0].set_xlabel("Weight (negative = ham)")
    axes[1].barh(names[spam_indices][::-1], weights[spam_indices][::-1], color=COLORS["spam"], alpha=0.85)
    axes[1].set_title("Top SPAM-indicating words")
    axes[1].set_xlabel("Weight (positive = spam)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Most informative features - {model.named_steps['classifier'].__class__.__name__}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------
def purity_score(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Fraction of points that belong to the majority class of their cluster."""
    table = pd.crosstab(pd.Series(cluster_labels, name="cluster"), pd.Series(y_true, name="label"))
    return float(table.max(axis=1).sum() / len(y_true))


def safe_silhouette(X, labels: np.ndarray) -> float:
    sample_size = min(2000, X.shape[0])
    try:
        return float(
            silhouette_score(
                X, labels, sample_size=sample_size, random_state=RANDOM_STATE
            )
        )
    except Exception:
        # Fallback: project to dense components first.
        reducer = TruncatedSVD(n_components=min(100, X.shape[1] - 1), random_state=RANDOM_STATE)
        dense = reducer.fit_transform(X)
        return float(
            silhouette_score(
                dense, labels, sample_size=sample_size, random_state=RANDOM_STATE
            )
        )


def run_kmeans(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, TfidfVectorizer, np.ndarray]:
    """Cluster the emails without using labels, then compare clusters to labels."""
    vectorizer = TfidfVectorizer(max_features=10_000, stop_words="english")
    X_all = vectorizer.fit_transform(df["text"])
    y_all = df["label"].to_numpy()

    results: list[dict[str, float]] = []
    for k in (2, 3, 4):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_all)
        results.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": safe_silhouette(X_all, labels),
                "adjusted_rand_index": float(adjusted_rand_score(y_all, labels)),
                "normalized_mutual_info": float(normalized_mutual_info_score(y_all, labels)),
                "purity": purity_score(y_all, labels),
            }
        )

    # Elbow curve for K = 2..8
    elbow_rows: list[dict[str, float]] = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_all)
        elbow_rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": safe_silhouette(X_all, labels),
            }
        )

    return pd.DataFrame(results), pd.DataFrame(elbow_rows), vectorizer, X_all


def plot_kmeans(
    df: pd.DataFrame,
    X_all,
    elbow: pd.DataFrame,
    kmeans_results: pd.DataFrame,
    path_elbow: Path,
    path_scatter: Path,
) -> None:
    # Elbow + silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(elbow["k"], elbow["inertia"], marker="o", color="#4c72b0")
    axes[0].set_title("K-Means elbow curve")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Inertia (within-cluster distance)")
    axes[0].grid(alpha=0.3)
    axes[0].axvline(2, color="#d62728", linestyle="--", alpha=0.6, label="K = 2")
    axes[0].legend()

    axes[1].plot(elbow["k"], elbow["silhouette"], marker="s", color="#55a868")
    axes[1].set_title("Silhouette score vs K")
    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_elbow, bbox_inches="tight")
    plt.close(fig)

    # 2-D visualisation using TruncatedSVD
    reducer = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    coords = reducer.fit_transform(X_all)
    cluster_model = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = cluster_model.fit_predict(X_all)
    true_labels = df["label"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    scatter = axes[0].scatter(
        coords[:, 0], coords[:, 1], c=cluster_labels, cmap="viridis", s=14, alpha=0.75
    )
    axes[0].set_title("K-Means clusters (K = 2, labels ignored)")
    axes[0].set_xlabel("SVD component 1")
    axes[0].set_ylabel("SVD component 2")
    fig.colorbar(scatter, ax=axes[0], label="Cluster ID")

    mask_spam = true_labels == "spam"
    axes[1].scatter(coords[~mask_spam, 0], coords[~mask_spam, 1], c=COLORS["ham"], s=14, alpha=0.6, label="ham")
    axes[1].scatter(coords[mask_spam, 0], coords[mask_spam, 1], c=COLORS["spam"], s=14, alpha=0.6, label="spam")
    axes[1].set_title("True labels for comparison")
    axes[1].set_xlabel("SVD component 1")
    axes[1].set_ylabel("SVD component 2")
    axes[1].legend()

    explained = reducer.explained_variance_ratio_.sum() * 100
    fig.suptitle(f"K-Means vs true labels (2-D TruncatedSVD, {explained:.1f}% variance kept)")
    fig.tight_layout()
    fig.savefig(path_scatter, bbox_inches="tight")
    plt.close(fig)


def write_cluster_terms(
    vectorizer: TfidfVectorizer, X_all, path: Path, k_values: tuple[int, ...] = (2, 3), top_n: int = 10
) -> None:
    words = np.asarray(vectorizer.get_feature_names_out())
    lines: list[str] = ["K-Means cluster terms (TF-IDF centroids)", ""]
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(X_all)
        lines.append(f"K = {k}")
        for index, center in enumerate(model.cluster_centers_):
            top = words[np.argsort(center)[::-1][:top_n]]
            lines.append(f"  cluster {index}: {', '.join(top)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    view = df[columns] if columns else df
    try:
        return view.round(4).to_markdown(index=False)
    except Exception:
        return "```\n" + view.round(4).to_string(index=False) + "\n```"


def main() -> int:
    if not DATA_CSV.exists():
        print("ERROR: data/emails.csv not found. Run `python prepare_data.py` first.")
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 130
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 40)

    # ---------------------------------------------------------------- dataset
    df = pd.read_csv(DATA_CSV)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    counts = df["label"].value_counts()

    print("=" * 78)
    print("EMAIL SPAM DETECTION - TRAINING PIPELINE")
    print("=" * 78)
    print(f"Dataset            : {len(df)} emails")
    print(f"  ham              : {int(counts.get('ham', 0))}")
    print(f"  spam             : {int(counts.get('spam', 0))}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    print(f"Training split     : {len(X_train)} emails")
    print(f"Test split         : {len(X_test)} emails (20%, stratified)")
    print(f"Model selection    : {CV_FOLDS}-fold stratified CV on the training split\n")

    # ------------------------------------------------------ supervised models
    print("-" * 78)
    print("1) SUPERVISED EXPERIMENTS")
    print("-" * 78)

    rows: list[dict[str, object]] = []
    fitted: dict[str, Pipeline] = {}

    for experiment in make_experiments():
        row, pipeline = fit_and_evaluate(experiment, X_train, y_train, X_test, y_test)
        rows.append(row)
        fitted[str(row["experiment"])] = pipeline
        print(
            f"{row['experiment']:<52} "
            f"CV F1={row['cv_f1_mean']:.4f}  Test F1={row['test_f1']:.4f}"
        )

    results = pd.DataFrame(rows)

    # ------------------------------------------------------------- alpha sweep
    print("\n" + "-" * 78)
    print("2) MULTINOMIAL NB - ALPHA SWEEP (TF-IDF + stopwords)")
    print("-" * 78)

    sweep_rows: list[dict[str, object]] = []
    for alpha in ALPHAS:
        experiment = {
            "experiment": f"E3a TF-IDF + stopwords + MultinomialNB (alpha={alpha:g})",
            "algorithm": "Multinomial NB",
            "features": f"TF-IDF (20k) + stopwords, alpha={alpha:g}",
            "pipeline": tfidf_nb_pipeline(
                max_features=20_000,
                stop_words="english",
                classifier_kwargs={"alpha": alpha},
            ),
        }
        row, _ = fit_and_evaluate(experiment, X_train, y_train, X_test, y_test)
        sweep_rows.append({"alpha": alpha, **row})
        print(f"alpha={alpha:<4}  CV F1={row['cv_f1_mean']:.4f}  Test F1={row['test_f1']:.4f}")

    sweep = pd.DataFrame(sweep_rows)
    best_sweep = sweep.loc[sweep["cv_f1_mean"].idxmax()]
    best_alpha = float(best_sweep["alpha"])

    if best_alpha != 1.0:
        tuned_name = f"E3-tuned TF-IDF + stopwords + MultinomialNB (alpha={best_alpha:g})"
        tuned_pipeline = tfidf_nb_pipeline(
            max_features=20_000,
            stop_words="english",
            classifier_kwargs={"alpha": best_alpha},
        )
        start = time.perf_counter()
        tuned_pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        tuned_test = evaluate_on_test(tuned_pipeline, X_test, y_test)
        tuned_row = {
            "experiment": tuned_name,
            "algorithm": "Multinomial NB",
            "features": f"TF-IDF (20k) + stopwords (alpha={best_alpha:g})",
            "cv_accuracy_mean": float(best_sweep["cv_accuracy_mean"]),
            "cv_accuracy_std": float(best_sweep["cv_accuracy_std"]),
            "cv_precision_mean": float(best_sweep["cv_precision_mean"]),
            "cv_precision_std": float(best_sweep["cv_precision_std"]),
            "cv_recall_mean": float(best_sweep["cv_recall_mean"]),
            "cv_recall_std": float(best_sweep["cv_recall_std"]),
            "cv_f1_mean": float(best_sweep["cv_f1_mean"]),
            "cv_f1_std": float(best_sweep["cv_f1_std"]),
            "cv_roc_auc_mean": float(best_sweep["cv_roc_auc_mean"]),
            "cv_roc_auc_std": float(best_sweep["cv_roc_auc_std"]),
            "cv_fit_seconds": float(best_sweep["cv_fit_seconds"]),
            **{f"test_{key}": value for key, value in tuned_test.items()},
            "fit_seconds": float(fit_seconds),
        }
        rows.append(tuned_row)
        fitted[tuned_name] = tuned_pipeline
        print(f"\nTuned model added: {tuned_name}")
        print(f"  CV F1={tuned_row['cv_f1_mean']:.4f}  Test F1={tuned_row['test_f1']:.4f}")

    all_results = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)

    # ---------------------------------------------------------- model selection
    nb_mask = all_results["algorithm"].isin(["Multinomial NB", "Bernoulli NB"])
    nb_results = all_results[nb_mask]
    best_row = nb_results.iloc[0]
    best_name = str(best_row["experiment"])
    best_pipeline = fitted[best_name]

    best_overall = all_results.loc[all_results["test_f1"].idxmax()]
    best_comparison_test_f1 = float(best_overall["test_f1"])

    print("\n" + "=" * 78)
    print("3) SELECTED MODEL")
    print("=" * 78)
    print(f"Selected (best Naive Bayes by CV F1): {best_name}")
    print(f"  CV F1   : {best_row['cv_f1_mean']:.4f} +/- {best_row['cv_f1_std']:.4f}")
    print(f"  Test F1 : {best_row['test_f1']:.4f}")
    print(
        f"  Note    : best F1 in the whole comparison was "
        f"{best_comparison_test_f1:.4f} ({best_overall['experiment']})"
    )

    predictions = best_pipeline.predict(X_test)
    print("\nClassification report (test split):")
    print(
        classification_report(
            y_test, predictions, labels=["ham", "spam"], target_names=["ham", "spam"], digits=4
        )
    )

    # ------------------------------------------------------------------ outputs
    column_order = [
        "experiment",
        "algorithm",
        "features",
        "cv_accuracy_mean",
        "cv_accuracy_std",
        "cv_precision_mean",
        "cv_precision_std",
        "cv_recall_mean",
        "cv_recall_std",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "cv_fit_seconds",
        "fit_seconds",
    ]
    all_results[column_order].round(4).to_csv(REPORTS_DIR / "supervised_results.csv", index=False)
    sweep[column_order[3:] + ["alpha"]].round(4).to_csv(REPORTS_DIR / "alpha_sweep.csv", index=False)

    plot_model_comparison(all_results, REPORTS_DIR / "model_comparison.png")
    plot_alpha_sweep(sweep, REPORTS_DIR / "alpha_sweep.png")
    matrix = plot_confusion_matrix(best_pipeline, X_test, y_test, REPORTS_DIR / "confusion_matrix.png")
    plot_top_features(best_pipeline, REPORTS_DIR / "top_features.png")

    tn, fp, fn, tp = matrix.ravel()
    print("Confusion matrix (test split):")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")

    # ------------------------------------------------------------- unsupervised
    print("\n" + "-" * 78)
    print("4) UNSUPERVISED LEARNING - K-MEANS")
    print("-" * 78)
    kmeans_results, elbow, kmeans_vectorizer, X_all = run_kmeans(df)
    print(kmeans_results.round(4).to_string(index=False))
    kmeans_results.round(4).to_csv(REPORTS_DIR / "kmeans_results.csv", index=False)
    plot_kmeans(
        df,
        X_all,
        elbow,
        kmeans_results,
        REPORTS_DIR / "kmeans_elbow.png",
        REPORTS_DIR / "kmeans_clusters.png",
    )
    write_cluster_terms(kmeans_vectorizer, X_all, REPORTS_DIR / "kmeans_cluster_terms.txt")

    # ------------------------------------------------------------ save artifacts
    joblib.dump(best_pipeline, MODEL_PATH)

    class_counts = {str(k): int(v) for k, v in counts.items()}
    trained_at = datetime.now().isoformat(timespec="seconds")
    metrics_payload = {
        "model_name": best_name,
        "algorithm": str(best_row["algorithm"]),
        "features": str(best_row["features"]),
        "selection_rule": "Best Naive Bayes variant by mean 5-fold stratified CV F1 on the training split",
        "trained_at": trained_at,
        "dataset_size": int(len(df)),
        "class_distribution": class_counts,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv": {
            "accuracy": float(best_row["cv_accuracy_mean"]),
            "precision": float(best_row["cv_precision_mean"]),
            "recall": float(best_row["cv_recall_mean"]),
            "f1": float(best_row["cv_f1_mean"]),
            "roc_auc": float(best_row["cv_roc_auc_mean"]),
        },
        "test": {
            "accuracy": float(best_row["test_accuracy"]),
            "precision": float(best_row["test_precision"]),
            "recall": float(best_row["test_recall"]),
            "f1": float(best_row["test_f1"]),
            "roc_auc": float(best_row["test_roc_auc"]),
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    best_info = f"""Email Spam Detection - selected model
=====================================
Selected experiment : {best_name}
Algorithm           : {best_row['algorithm']}
Features            : {best_row['features']}
Selection rule      : {metrics_payload['selection_rule']}
Trained at          : {trained_at}

Dataset             : {len(df)} emails (ham={class_counts.get('ham', 0)}, spam={class_counts.get('spam', 0)})
Train / test sizes  : {len(X_train)} / {len(X_test)} (stratified 80/20, random_state={RANDOM_STATE})

Cross-validation (5-fold on the training split)
  Accuracy          : {best_row['cv_accuracy_mean']:.4f} +/- {best_row['cv_accuracy_std']:.4f}
  Precision (spam)  : {best_row['cv_precision_mean']:.4f} +/- {best_row['cv_precision_std']:.4f}
  Recall    (spam)  : {best_row['cv_recall_mean']:.4f} +/- {best_row['cv_recall_std']:.4f}
  F1        (spam)  : {best_row['cv_f1_mean']:.4f} +/- {best_row['cv_f1_std']:.4f}
  ROC-AUC           : {best_row['cv_roc_auc_mean']:.4f} +/- {best_row['cv_roc_auc_std']:.4f}

Final hold-out test evaluation
  Accuracy          : {best_row['test_accuracy']:.4f}
  Precision (spam)  : {best_row['test_precision']:.4f}
  Recall    (spam)  : {best_row['test_recall']:.4f}
  F1        (spam)  : {best_row['test_f1']:.4f}
  ROC-AUC           : {best_row['test_roc_auc']:.4f}
  Confusion matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}

Saved pipeline      : {MODEL_PATH.relative_to(ROOT)}
"""
    (MODELS_DIR / "best_model_info.txt").write_text(best_info, encoding="utf-8")

    # -------------------------------------------------------- results_summary.md
    summary_columns = [
        "experiment",
        "algorithm",
        "cv_f1_mean",
        "cv_f1_std",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
    ]
    kmeans_columns = [
        "k",
        "inertia",
        "silhouette",
        "adjusted_rand_index",
        "normalized_mutual_info",
        "purity",
    ]
    summary = f"""# Experimental results (auto-generated)

Generated on **{trained_at}** by `train_models.py`.

## Dataset and protocol

- Dataset: **{len(df)} emails** (ham = {class_counts.get('ham', 0)}, spam = {class_counts.get('spam', 0)})
- Split: stratified **80/20** train/test (`random_state={RANDOM_STATE}`)
- Training emails: **{len(X_train)}** / Test emails: **{len(X_test)}**
- Model selection: **{CV_FOLDS}-fold stratified cross-validation on the training split only**
- Final evaluation: one pass on the untouched hold-out test split

## Supervised learning (sorted by CV F1)

{markdown_table(all_results, summary_columns)}

> `cv_*` = mean cross-validation score on the training split; `test_*` = hold-out test score.
> The model is selected by **CV F1**, not by the test score.

## MultinomialNB alpha sweep

{markdown_table(sweep, ["alpha", "cv_f1_mean", "cv_f1_std", "test_accuracy", "test_f1"])}

## Unsupervised learning - K-Means

{markdown_table(kmeans_results, kmeans_columns)}

K-Means never sees the labels while clustering. ARI, NMI and purity are computed
afterwards only to compare the discovered clusters with the true spam/ham labels.
Cluster IDs are arbitrary, so purity is the easiest metric to interpret.

## Selected model

- **{best_name}**
- CV F1 = **{best_row['cv_f1_mean']:.4f} +/- {best_row['cv_f1_std']:.4f}**
- Test F1 = **{best_row['test_f1']:.4f}**, accuracy = **{best_row['test_accuracy']:.4f}**
- Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}
- Saved to `models/spam_classifier.joblib`

## Figures

| File | Content |
| --- | --- |
| `class_distribution.png` | Ham vs spam counts |
| `email_length_by_class.png` | Email length distributions |
| `top_words_by_class.png` | Most frequent words per class |
| `model_comparison.png` | CV F1 vs test F1 for every experiment |
| `alpha_sweep.png` | Effect of MultinomialNB alpha |
| `confusion_matrix.png` | Errors of the selected model |
| `top_features.png` | Most informative spam/ham words |
| `kmeans_elbow.png` | Inertia and silhouette vs K |
| `kmeans_clusters.png` | K-Means clusters vs true labels (2-D SVD) |
"""
    (REPORTS_DIR / "results_summary.md").write_text(summary, encoding="utf-8")

    print("\n" + "=" * 78)
    print("ARTIFACTS WRITTEN")
    print("=" * 78)
    for path in [
        REPORTS_DIR / "supervised_results.csv",
        REPORTS_DIR / "alpha_sweep.csv",
        REPORTS_DIR / "kmeans_results.csv",
        REPORTS_DIR / "results_summary.md",
        MODEL_PATH,
        MODELS_DIR / "metrics.json",
        MODELS_DIR / "best_model_info.txt",
    ]:
        print(f"  {path.relative_to(ROOT)}")

    print("\nNext step: streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
