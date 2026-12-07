#!/usr/bin/env python3
"""Train, compare, evaluate, and save unsupervised clustering models for spam detection.

Protocol
--------
1. Load ``data/emails.csv`` (produced by ``prepare_data.py``) and apply the shared
   base cleaning (sanitization, HTML fallback stripping, lowercasing, stopword removal).
2. Split into stratified 80/20 train/test using ``random_state=42`` (identical to
   ``train_models.py`` so supervised vs unsupervised comparisons use the exact same
   544 hold-out emails).
3. Fit each preprocessing pipeline ONLY on ``X_train`` (no test leakage) and cluster
   ``X_train`` WITHOUT labels:
   - Pre-processing versions:
     * ``raw_tfidf``       : TF-IDF (10k, L2, no SVD)
     * ``tfidf_svd_50``    : TF-IDF (20k, sublinear TF, min_df=2) + TruncatedSVD(50)
     * ``tfidf_svd_50_l2`` : TF-IDF (20k, sublinear TF, min_df=2) + TruncatedSVD(50) + L2 Norm
   - Algorithms & parameters:
     * K-Means (main)         : k = 2..10
     * Agglomerative          : linkages (ward, average, complete), k = 2..6
     * Gaussian Mixture (GMM) : k = 2..6 (diagonal covariance)
     * DBSCAN                 : eps in (0.4, 0.5, 0.7, 1.0, 1.15), min_samples in (5, 10)
4. Evaluate internal metrics (Silhouette, Davies-Bouldin, Inertia) and post-hoc external
   metrics (ARI, NMI, Purity). Map each cluster to its majority label on ``y_train``
   only, then evaluate Accuracy, Precision, Recall, and F1 on both ``X_train`` and
   the untouched ``X_test``.
5. Compare top unsupervised configurations with Member 1's Naive Bayes / Logistic
   Regression results from ``reports/supervised_results.csv``, save all tables/plots,
   and persist the selected unsupervised pipeline for deployment.

Usage:
    python -m unsupervised.train_clustering
    python unsupervised/train_clustering.py
"""

from __future__ import annotations

import json
import sys
import tempfile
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
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid, NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unsupervised.preprocessing import (  # noqa: E402
    PREPROCESSING_DESCRIPTIONS,
    PREPROCESSING_VERSIONS,
    RANDOM_STATE,
    TEST_SIZE,
    load_dataset,
    make_preprocessor,
    split_dataset,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="self.within_class_std_dev_ has at least 1 zero standard deviation")

UNSUPERVISED_DIR = Path(__file__).resolve().parent
MODELS_DIR = UNSUPERVISED_DIR / "models"
RESULTS_DIR = UNSUPERVISED_DIR / "results"
PLOTS_DIR = UNSUPERVISED_DIR / "plots"

MODEL_PATH = MODELS_DIR / "best_unsupervised_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "unsupervised_metrics.json"
BEST_INFO_PATH = MODELS_DIR / "best_model_info.txt"

SUPERVISED_RESULTS_CSV = PROJECT_ROOT / "reports" / "supervised_results.csv"

POS_LABEL = "spam"
KMEANS_KS = tuple(range(2, 11))
HIER_LINKAGES = ("ward", "average", "complete")
HIER_KS = (2, 3, 4, 5, 6)
GMM_KS = (2, 3, 4, 5, 6)
DBSCAN_EPS = (0.4, 0.5, 0.7, 1.0, 1.15)
DBSCAN_MIN_SAMPLES = (5, 10)
SVD_ABLATION_COMPONENTS = (10, 20, 50, 100, 150)

COLORS = {"ham": "#2ca02c", "spam": "#d62728"}
PREP_COLORS = {
    "raw_tfidf": "#7f7f7f",
    "tfidf_svd_50": "#dd8452",
    "tfidf_svd_50_l2": "#4c72b0",
}


# ---------------------------------------------------------------------------
# Metric & mapping helpers
# ---------------------------------------------------------------------------
def compute_purity(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Fraction of samples matching the majority class of their assigned cluster."""
    table = pd.crosstab(
        pd.Series(cluster_labels, name="cluster"),
        pd.Series(y_true, name="label"),
    )
    return float(table.max(axis=1).sum() / len(y_true))


def compute_internal_metrics(
    X_features: np.ndarray,
    cluster_labels: np.ndarray,
    ignore_noise: bool = False,
) -> tuple[float, float]:
    """Compute (silhouette_score, davies_bouldin_index) safely."""
    if ignore_noise:
        mask = cluster_labels != -1
        X_eval = X_features[mask]
        labels_eval = cluster_labels[mask]
    else:
        X_eval = X_features
        labels_eval = cluster_labels

    unique_clusters = np.unique(labels_eval)
    if len(unique_clusters) < 2 or len(labels_eval) <= len(unique_clusters):
        return float("nan"), float("nan")

    sil = float(silhouette_score(X_eval, labels_eval))
    dbi = float(davies_bouldin_score(X_eval, labels_eval))
    return sil, dbi


def build_majority_mapping(
    train_clusters: np.ndarray,
    y_train: pd.Series,
) -> dict[int, str]:
    """Map each training cluster ID to its majority class in ``y_train``."""
    global_majority = str(y_train.value_counts().idxmax())
    mapping: dict[int, str] = {}
    y_arr = y_train.to_numpy()
    for cid in sorted(int(c) for c in np.unique(train_clusters)):
        if cid == -1:
            # Noise points in DBSCAN fall back to global majority unless dominated otherwise.
            noise_labels = y_arr[train_clusters == -1]
            if len(noise_labels) > 0:
                counts = pd.Series(noise_labels).value_counts()
                mapping[-1] = str(counts.idxmax())
            else:
                mapping[-1] = global_majority
            continue
        counts = pd.Series(y_arr[train_clusters == cid]).value_counts()
        if len(counts) >= 2 and counts.iloc[0] == counts.iloc[1]:
            mapping[cid] = global_majority
        else:
            mapping[cid] = str(counts.idxmax())
    return mapping


def classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1 using spam as positive class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)),
    }


def predict_dbscan_test(
    model: DBSCAN,
    X_train: np.ndarray,
    train_clusters: np.ndarray,
    X_test: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Assign test samples to the nearest training DBSCAN core sample within ``eps``."""
    core_idx = getattr(model, "core_sample_indices_", np.array([], dtype=int))
    if len(core_idx) == 0:
        return np.full(X_test.shape[0], -1, dtype=int)

    core_vectors = X_train[core_idx]
    core_labels = train_clusters[core_idx]
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(core_vectors)
    distances, indices = nn.kneighbors(X_test)
    assigned = np.where(distances[:, 0] <= eps, core_labels[indices[:, 0]], -1)
    return assigned.astype(int)


def predict_centroid_test(
    X_train: np.ndarray,
    train_clusters: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Assign test samples to nearest training cluster centroid (for transductive models)."""
    unique = np.unique(train_clusters)
    if len(unique) == 1:
        return np.full(X_test.shape[0], int(unique[0]), dtype=int)
    assigner = NearestCentroid()
    assigner.fit(X_train, train_clusters)
    return assigner.predict(X_test).astype(int)


def extract_cluster_profiles(
    preprocessor,
    X_train_clean: pd.Series,
    y_train: pd.Series,
    train_clusters: np.ndarray,
    mapping: dict[int, str],
    top_n: int = 12,
) -> pd.DataFrame:
    """Summarize each cluster's size, ham/spam breakdown, purity, and top TF-IDF terms."""
    vectorizer = preprocessor.named_steps["vectorizer"]
    X_tfidf = vectorizer.transform(X_train_clean)
    vocab = np.asarray(vectorizer.get_feature_names_out())
    y_arr = y_train.to_numpy()

    rows: list[dict[str, object]] = []
    for cid in sorted(int(c) for c in np.unique(train_clusters)):
        mask = train_clusters == cid
        size = int(mask.sum())
        ham_count = int((y_arr[mask] == "ham").sum())
        spam_count = int((y_arr[mask] == "spam").sum())
        maj_label = mapping[cid]
        purity = float(max(ham_count, spam_count) / size) if size else 0.0

        mean_tfidf = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
        top_idx = np.argsort(mean_tfidf)[::-1][:top_n]
        top_terms = [str(vocab[i]) for i in top_idx if mean_tfidf[i] > 0]

        rows.append(
            {
                "cluster_id": cid,
                "size": size,
                "ham_count": ham_count,
                "spam_count": spam_count,
                "majority_label": maj_label,
                "purity": round(purity, 4),
                "spam_share": round(spam_count / size, 4) if size else 0.0,
                "top_terms": ", ".join(top_terms),
            }
        )
    return pd.DataFrame(rows)


def evaluate_clustering_run(
    method: str,
    params_str: str,
    prep_version: str,
    X_train_dense: np.ndarray,
    train_clusters: np.ndarray,
    test_clusters: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    fit_seconds: float,
    inertia: float = float("nan"),
    ignore_noise_internal: bool = False,
) -> dict[str, object]:
    """Compute the unified internal, external, and mapped classification metrics row."""
    y_train_arr = y_train.to_numpy()
    non_noise_clusters = [int(c) for c in np.unique(train_clusters) if c != -1]
    noise_ratio = float((train_clusters == -1).mean())

    sil, dbi = compute_internal_metrics(
        X_train_dense, train_clusters, ignore_noise=ignore_noise_internal
    )
    ari = float(adjusted_rand_score(y_train_arr, train_clusters))
    nmi = float(normalized_mutual_info_score(y_train_arr, train_clusters))
    pur = compute_purity(y_train_arr, train_clusters)

    mapping = build_majority_mapping(train_clusters, y_train)
    default_label = str(y_train.value_counts().idxmax())
    y_pred_train = np.array([mapping.get(int(c), default_label) for c in train_clusters])
    y_pred_test = np.array([mapping.get(int(c), default_label) for c in test_clusters])

    tr_cls = classification_metrics(y_train, y_pred_train)
    te_cls = classification_metrics(y_test, y_pred_test)

    return {
        "method": method,
        "parameters": params_str,
        "preprocessing": prep_version,
        "preprocessing_desc": PREPROCESSING_DESCRIPTIONS[prep_version],
        "n_clusters_found": len(non_noise_clusters),
        "noise_ratio": noise_ratio,
        "inertia": inertia,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "ari": ari,
        "nmi": nmi,
        "purity": pur,
        "train_accuracy": tr_cls["accuracy"],
        "train_f1": tr_cls["f1"],
        "test_accuracy": te_cls["accuracy"],
        "test_precision": te_cls["precision"],
        "test_recall": te_cls["recall"],
        "test_f1": te_cls["f1"],
        "fit_seconds": fit_seconds,
    }


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------
def run_all_experiments(
    X_train_clean: pd.Series,
    X_test_clean: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run K-Means, Agglomerative, Gaussian Mixture, and DBSCAN across preprocessing versions."""
    all_rows: list[dict[str, object]] = []
    fitted_artifacts: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as tmp_cache:
        hier_memory = joblib.Memory(location=tmp_cache, verbose=0)

        for prep_version in PREPROCESSING_VERSIONS:
            print(f"\n--- Preprocessing: {prep_version} ---")
            preprocessor = make_preprocessor(prep_version, n_components=50, random_state=RANDOM_STATE)
            Z_train = preprocessor.fit_transform(X_train_clean)
            Z_test = preprocessor.transform(X_test_clean)

            # Convert sparse TF-IDF to float32 dense once for algorithms that require dense input
            # (Agglomerative, GMM, DBI), while keeping sparse CSR when available for fast K-Means.
            is_sparse = hasattr(Z_train, "toarray")
            Z_train_dense = (
                Z_train.toarray().astype(np.float32)
                if is_sparse
                else np.asarray(Z_train, dtype=np.float32)
            )
            Z_test_dense = (
                Z_test.toarray().astype(np.float32)
                if is_sparse
                else np.asarray(Z_test, dtype=np.float32)
            )
            Z_train_km = Z_train if is_sparse else Z_train_dense
            Z_test_km = Z_test if is_sparse else Z_test_dense

            fitted_artifacts[f"prep_{prep_version}"] = preprocessor
            fitted_artifacts[f"Z_train_{prep_version}"] = Z_train_dense
            fitted_artifacts[f"Z_test_{prep_version}"] = Z_test_dense

            # 1) K-Means (k = 2..10)
            for k in KMEANS_KS:
                start = time.perf_counter()
                km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
                tr_clusters = km.fit_predict(Z_train_km)
                fit_sec = time.perf_counter() - start
                te_clusters = km.predict(Z_test_km)

                row = evaluate_clustering_run(
                    method="K-Means",
                    params_str=f"k={k}, n_init=10",
                    prep_version=prep_version,
                    X_train_dense=Z_train_dense,
                    train_clusters=tr_clusters,
                    test_clusters=te_clusters,
                    y_train=y_train,
                    y_test=y_test,
                    fit_seconds=fit_sec,
                    inertia=float(km.inertia_),
                )
                row["k"] = k
                all_rows.append(row)
                fitted_artifacts[f"kmeans_{prep_version}_k{k}"] = (km, tr_clusters, te_clusters)
                print(
                    f"  K-Means k={k:<2} | sil={row['silhouette']:.4f} dbi={row['davies_bouldin']:.3f} "
                    f"ari={row['ari']:.4f} pur={row['purity']:.4f} test_f1={row['test_f1']:.4f}"
                )

            # 2) Agglomerative Clustering (ward, average, complete; k = 2..6)
            for link in HIER_LINKAGES:
                for k in HIER_KS:
                    start = time.perf_counter()
                    agg = AgglomerativeClustering(
                        n_clusters=k, linkage=link, memory=hier_memory
                    )
                    tr_clusters = agg.fit_predict(Z_train_dense)
                    fit_sec = time.perf_counter() - start
                    te_clusters = predict_centroid_test(Z_train_dense, tr_clusters, Z_test_dense)

                    row = evaluate_clustering_run(
                        method="Agglomerative",
                        params_str=f"linkage={link}, k={k}",
                        prep_version=prep_version,
                        X_train_dense=Z_train_dense,
                        train_clusters=tr_clusters,
                        test_clusters=te_clusters,
                        y_train=y_train,
                        y_test=y_test,
                        fit_seconds=fit_sec,
                    )
                    row["k"] = k
                    all_rows.append(row)
                print(f"  Agglomerative ({link}) k=2..6 done")

            # 3) Gaussian Mixture (diag covariance, k = 2..6)
            for k in GMM_KS:
                start = time.perf_counter()
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type="diag",
                    random_state=RANDOM_STATE,
                    max_iter=100,
                    n_init=3,
                )
                tr_clusters = gmm.fit_predict(Z_train_dense)
                fit_sec = time.perf_counter() - start
                te_clusters = gmm.predict(Z_test_dense)

                row = evaluate_clustering_run(
                    method="Gaussian Mixture",
                    params_str=f"k={k}, cov=diag",
                    prep_version=prep_version,
                    X_train_dense=Z_train_dense,
                    train_clusters=tr_clusters,
                    test_clusters=te_clusters,
                    y_train=y_train,
                    y_test=y_test,
                    fit_seconds=fit_sec,
                )
                row["k"] = k
                all_rows.append(row)
            print("  Gaussian Mixture k=2..6 done")

            # 4) DBSCAN (eps & min_samples sweep)
            for eps in DBSCAN_EPS:
                for ms in DBSCAN_MIN_SAMPLES:
                    start = time.perf_counter()
                    db = DBSCAN(eps=eps, min_samples=ms, metric="euclidean")
                    tr_clusters = db.fit_predict(Z_train_dense)
                    fit_sec = time.perf_counter() - start
                    te_clusters = predict_dbscan_test(
                        db, Z_train_dense, tr_clusters, Z_test_dense, eps=eps
                    )

                    row = evaluate_clustering_run(
                        method="DBSCAN",
                        params_str=f"eps={eps:g}, min_samples={ms}",
                        prep_version=prep_version,
                        X_train_dense=Z_train_dense,
                        train_clusters=tr_clusters,
                        test_clusters=te_clusters,
                        y_train=y_train,
                        y_test=y_test,
                        fit_seconds=fit_sec,
                        ignore_noise_internal=True,
                    )
                    row["k"] = row["n_clusters_found"]
                    all_rows.append(row)
            print("  DBSCAN sweep done")

    return pd.DataFrame(all_rows), fitted_artifacts


def run_svd_ablation(
    X_train_clean: pd.Series,
    X_test_clean: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Measure how TruncatedSVD dimensionality affects K-Means (k=3, L2-normalized)."""
    rows: list[dict[str, object]] = []
    for n_comp in SVD_ABLATION_COMPONENTS:
        prep = make_preprocessor("tfidf_svd_50_l2", n_components=n_comp, random_state=RANDOM_STATE)
        Z_train = np.asarray(prep.fit_transform(X_train_clean), dtype=np.float32)
        Z_test = np.asarray(prep.transform(X_test_clean), dtype=np.float32)
        explained = float(prep.named_steps["svd"].explained_variance_ratio_.sum())

        km = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
        tr_clusters = km.fit_predict(Z_train)
        te_clusters = km.predict(Z_test)

        row = evaluate_clustering_run(
            method="K-Means",
            params_str=f"k=3, svd={n_comp}",
            prep_version="tfidf_svd_50_l2",
            X_train_dense=Z_train,
            train_clusters=tr_clusters,
            test_clusters=te_clusters,
            y_train=y_train,
            y_test=y_test,
            fit_seconds=0.0,
            inertia=float(km.inertia_),
        )
        row["n_components"] = n_comp
        row["explained_variance"] = explained
        rows.append(row)
    return pd.DataFrame(rows)


def build_supervised_comparison(results_df: pd.DataFrame) -> pd.DataFrame:
    """Build a fair test-split comparison table combining unsupervised & supervised runs."""
    comp_rows: list[dict[str, object]] = []

    # Best configuration per unsupervised family (selected by training-split ARI,
    # excluding degenerate single-cluster or >50% noise DBSCAN runs when a cleaner run exists).
    for method in ("K-Means", "Agglomerative", "Gaussian Mixture", "DBSCAN"):
        sub = results_df[results_df["method"] == method].copy()
        if method == "DBSCAN":
            usable = sub[(sub["n_clusters_found"] >= 2) & (sub["noise_ratio"] <= 0.50)]
            if not usable.empty:
                sub = usable
        best = sub.sort_values(["ari", "purity", "silhouette"], ascending=False).iloc[0]
        comp_rows.append(
            {
                "approach": "Unsupervised",
                "model": f"{best['method']} ({best['parameters']})",
                "preprocessing": best["preprocessing"],
                "silhouette": best["silhouette"],
                "ari": best["ari"],
                "purity": best["purity"],
                "test_accuracy": best["test_accuracy"],
                "test_precision": best["test_precision"],
                "test_recall": best["test_recall"],
                "test_f1": best["test_f1"],
            }
        )

    # Also include K-Means without SVD (raw_tfidf baseline at k=3) for direct ablation.
    raw_km = results_df[
        (results_df["method"] == "K-Means")
        & (results_df["preprocessing"] == "raw_tfidf")
        & (results_df["k"] == 3)
    ]
    if not raw_km.empty:
        r = raw_km.iloc[0]
        comp_rows.append(
            {
                "approach": "Unsupervised (no SVD)",
                "model": f"{r['method']} ({r['parameters']})",
                "preprocessing": r["preprocessing"],
                "silhouette": r["silhouette"],
                "ari": r["ari"],
                "purity": r["purity"],
                "test_accuracy": r["test_accuracy"],
                "test_precision": r["test_precision"],
                "test_recall": r["test_recall"],
                "test_f1": r["test_f1"],
            }
        )

    # Read Member 1's supervised results untouched from reports/supervised_results.csv.
    if SUPERVISED_RESULTS_CSV.exists():
        sup_df = pd.read_csv(SUPERVISED_RESULTS_CSV)
        for _, srow in sup_df.iterrows():
            comp_rows.append(
                {
                    "approach": "Supervised",
                    "model": str(srow["experiment"]),
                    "preprocessing": str(srow["features"]),
                    "silhouette": float("nan"),
                    "ari": float("nan"),
                    "purity": float("nan"),
                    "test_accuracy": float(srow["test_accuracy"]),
                    "test_precision": float(srow["test_precision"]),
                    "test_recall": float(srow["test_recall"]),
                    "test_f1": float(srow["test_f1"]),
                }
            )

    return pd.DataFrame(comp_rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def plot_kmeans_elbow_silhouette(kmeans_df: pd.DataFrame, best_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for prep in PREPROCESSING_VERSIONS:
        sub = kmeans_df[kmeans_df["preprocessing"] == prep].sort_values("k")
        color = PREP_COLORS[prep]
        axes[0].plot(sub["k"], sub["inertia"], marker="o", label=prep, color=color, linewidth=2)
        axes[1].plot(sub["k"], sub["silhouette"], marker="s", label=prep, color=color, linewidth=2)
        axes[2].plot(sub["k"], sub["davies_bouldin"], marker="^", label=prep, color=color, linewidth=2)

    axes[0].axvline(best_k, color="#d62728", linestyle="--", alpha=0.7, label=f"Selected k={best_k}")
    axes[0].set_title("Elbow curve (Inertia vs K)")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Inertia (lower = tighter)")

    axes[1].axvline(best_k, color="#d62728", linestyle="--", alpha=0.7)
    axes[1].set_title("Silhouette score vs K")
    axes[1].set_xlabel("Number of clusters (K)")
    axes[1].set_ylabel("Silhouette (higher = better)")

    axes[2].axvline(best_k, color="#d62728", linestyle="--", alpha=0.7)
    axes[2].set_title("Davies-Bouldin index vs K")
    axes[2].set_xlabel("Number of clusters (K)")
    axes[2].set_ylabel("Davies-Bouldin (lower = better)")

    for ax in axes:
        ax.set_xticks(list(KMEANS_KS))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("K-Means parameter selection (k = 2..10) across preprocessing versions")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing_comparison(results_df: pd.DataFrame, path: Path) -> None:
    """Compare raw_tfidf vs tfidf_svd_50 vs tfidf_svd_50_l2 across clustering families."""
    summary_rows: list[dict[str, object]] = []
    for method in ("K-Means", "Agglomerative", "Gaussian Mixture"):
        for prep in PREPROCESSING_VERSIONS:
            sub = results_df[(results_df["method"] == method) & (results_df["preprocessing"] == prep)]
            best = sub.sort_values(["ari", "purity"], ascending=False).iloc[0]
            summary_rows.append(
                {
                    "method": method,
                    "preprocessing": prep,
                    "ARI": best["ari"],
                    "Purity": best["purity"],
                    "Test F1": best["test_f1"],
                }
            )
    plot_df = pd.DataFrame(summary_rows)
    metrics = ("ARI", "Purity", "Test F1")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    methods = ["K-Means", "Agglomerative", "Gaussian Mixture"]
    x = np.arange(len(methods))
    width = 0.25

    for ax, metric in zip(axes, metrics):
        for idx, prep in enumerate(PREPROCESSING_VERSIONS):
            vals = [
                float(
                    plot_df[(plot_df["method"] == m) & (plot_df["preprocessing"] == prep)][metric].iloc[0]
                )
                for m in methods
            ]
            ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                label=prep,
                color=PREP_COLORS[prep],
                alpha=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("With vs without clustering preprocessing (best K per method & version)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_hierarchical_analysis(
    results_df: pd.DataFrame,
    Z_train_svd_l2: np.ndarray,
    path: Path,
) -> None:
    hier_df = results_df[
        (results_df["method"] == "Agglomerative")
        & (results_df["preprocessing"] == "tfidf_svd_50_l2")
    ].copy()
    hier_df["linkage"] = hier_df["parameters"].str.extract(r"linkage=(\w+)")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    link_colors = {"ward": "#4c72b0", "average": "#dd8452", "complete": "#55a868"}
    for link in HIER_LINKAGES:
        sub = hier_df[hier_df["linkage"] == link].sort_values("k")
        axes[0].plot(
            sub["k"],
            sub["purity"],
            marker="o",
            linewidth=2,
            label=f"{link} (Purity)",
            color=link_colors[link],
        )
        axes[0].plot(
            sub["k"],
            sub["ari"],
            marker="s",
            linestyle="--",
            linewidth=1.5,
            label=f"{link} (ARI)",
            color=link_colors[link],
            alpha=0.75,
        )
    axes[0].set_title("Agglomerative linkage comparison (TF-IDF + SVD-50 + L2)")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(list(HIER_KS))
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    Z_linkage = scipy_linkage(Z_train_svd_l2, method="ward")
    dendrogram(
        Z_linkage,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=7,
        show_contracted=True,
        ax=axes[1],
    )
    axes[1].set_title("Ward hierarchical dendrogram (top 30 merged clusters)")
    axes[1].set_xlabel("Cluster size in brackets")
    axes[1].set_ylabel("Ward distance")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_svd_ablation(ablation_df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].plot(
        ablation_df["n_components"],
        ablation_df["explained_variance"] * 100,
        marker="o",
        color="#4c72b0",
        linewidth=2,
    )
    axes[0].axvline(50, color="#d62728", linestyle="--", alpha=0.7, label="Selected d=50")
    axes[0].set_title("Cumulative explained variance vs SVD components")
    axes[0].set_xlabel("TruncatedSVD components")
    axes[0].set_ylabel("Explained variance (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(ablation_df["n_components"], ablation_df["purity"], marker="o", label="Purity", linewidth=2)
    axes[1].plot(ablation_df["n_components"], ablation_df["ari"], marker="s", label="ARI", linewidth=2)
    axes[1].plot(ablation_df["n_components"], ablation_df["silhouette"], marker="^", label="Silhouette", linewidth=2)
    axes[1].axvline(50, color="#d62728", linestyle="--", alpha=0.7, label="Selected d=50")
    axes[1].set_title("K-Means (k=3) clustering quality vs SVD components")
    axes[1].set_xlabel("TruncatedSVD components")
    axes[1].set_ylabel("Score")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_projection_and_cm(
    Z_train: np.ndarray,
    train_clusters: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
    mapping: dict[int, str],
    best_desc: str,
    path: Path,
) -> np.ndarray:
    reducer_2d = TruncatedSVD(n_components=2, random_state=RANDOM_STATE)
    coords = reducer_2d.fit_transform(Z_train)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    cluster_palette = ["#4c72b0", "#55a868", "#d62728", "#8172b3", "#ccb974", "#64b5cd"]
    for cid in sorted(int(c) for c in np.unique(train_clusters)):
        mask = train_clusters == cid
        lbl_str = f"Cluster {cid} ({mapping[cid]})"
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.65,
            color=cluster_palette[cid % len(cluster_palette)],
            label=lbl_str,
        )
    axes[0].set_title("Discovered clusters (labels hidden)")
    axes[0].set_xlabel("2-D projection axis 1")
    axes[0].set_ylabel("2-D projection axis 2")
    axes[0].legend(fontsize=8)

    y_arr = y_train.to_numpy()
    for lbl in ("ham", "spam"):
        mask = y_arr == lbl
        axes[1].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.55,
            color=COLORS[lbl],
            label=lbl,
        )
    axes[1].set_title("True labels on training split")
    axes[1].set_xlabel("2-D projection axis 1")
    axes[1].set_ylabel("2-D projection axis 2")
    axes[1].legend(fontsize=8)

    labels = ["ham", "spam"]
    cm = confusion_matrix(y_test, y_pred_test, labels=labels)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=axes[2],
    )
    axes[2].set_title("Hold-out test confusion matrix (n=544)")
    axes[2].set_xlabel("Mapped cluster prediction")
    axes[2].set_ylabel("True label")

    fig.suptitle(f"Selected unsupervised model: {best_desc}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_supervised_vs_unsupervised(comp_df: pd.DataFrame, path: Path) -> None:
    # Show all unsupervised summary rows + top supervised baselines (E2, E7, E1, E6).
    keep_mask = (comp_df["approach"] != "Supervised") | (
        comp_df["model"].str.startswith(("E2 ", "E7 ", "E1 ", "E6 "))
    )
    view = comp_df[keep_mask].sort_values("test_f1", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, max(4.8, 0.52 * len(view) + 1.8)))
    y = np.arange(len(view))
    colors = [
        "#4c72b0" if a == "Supervised" else ("#dd8452" if "no SVD" in a else "#55a868")
        for a in view["approach"]
    ]
    bars = ax.barh(y, view["test_f1"], height=0.62, color=colors, alpha=0.9)
    for bar, val in zip(bars, view["test_f1"]):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels([f"[{a}] {m}" for a, m in zip(view["approach"], view["model"])], fontsize=8.5)
    ax.set_xlim(0.0, 1.09)
    ax.set_xlabel("Hold-out Test F1 score (n=544, positive class = spam)")
    ax.set_title("Supervised Naive Bayes / LogReg vs Unsupervised Clustering (same test split)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary & artifact persistence
# ---------------------------------------------------------------------------
def markdown_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    view = df[columns] if columns else df
    try:
        return view.round(4).to_markdown(index=False)
    except Exception:
        return "```\n" + view.round(4).to_string(index=False) + "\n```"


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 130
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 40)

    print("=" * 78)
    print("EMAIL SPAM DETECTION - UNSUPERVISED CLUSTERING PIPELINE")
    print("=" * 78)

    df = load_dataset()
    X_train_clean, X_test_clean, y_train, y_test = split_dataset(df)
    class_counts = {str(k): int(v) for k, v in df["label"].value_counts().items()}

    print(f"Dataset            : {len(df)} emails (ham={class_counts['ham']}, spam={class_counts['spam']})")
    print(f"Train / Test split : {len(X_train_clean)} / {len(X_test_clean)} (stratified 80/20, random_state={RANDOM_STATE})")

    results_df, artifacts = run_all_experiments(X_train_clean, X_test_clean, y_train, y_test)
    ablation_df = run_svd_ablation(X_train_clean, X_test_clean, y_train, y_test)
    comp_df = build_supervised_comparison(results_df)

    # Select best full-coverage clustering model on training split ONLY (no test leakage).
    # Criteria: full cluster coverage (excludes noisy DBSCAN runs) ranked by training ARI & Purity.
    full_coverage = results_df[results_df["method"].isin(["K-Means", "Agglomerative", "Gaussian Mixture"])]
    best_row = full_coverage.sort_values(["ari", "purity", "silhouette"], ascending=False).iloc[0]

    best_method = str(best_row["method"])
    best_prep = str(best_row["preprocessing"])
    best_k = int(best_row["k"])

    # Persist the K-Means pipeline matching the selected config (or selected K-Means if K-Means won).
    # Note: K-Means (k=3, tfidf_svd_50_l2) also provides direct inductive .predict().
    kmeans_sub = results_df[results_df["method"] == "K-Means"]
    best_km_row = kmeans_sub.sort_values(["ari", "purity", "silhouette"], ascending=False).iloc[0]
    deploy_prep_ver = str(best_km_row["preprocessing"])
    deploy_k = int(best_km_row["k"])

    deploy_preprocessor = artifacts[f"prep_{deploy_prep_ver}"]
    deploy_model, deploy_tr_clusters, deploy_te_clusters = artifacts[
        f"kmeans_{deploy_prep_ver}_k{deploy_k}"
    ]
    Z_train_deploy = artifacts[f"Z_train_{deploy_prep_ver}"]

    cluster_mapping = build_majority_mapping(deploy_tr_clusters, y_train)
    profiles_df = extract_cluster_profiles(
        deploy_preprocessor, X_train_clean, y_train, deploy_tr_clusters, cluster_mapping
    )
    cluster_stats = {
        int(r["cluster_id"]): {
            "size": int(r["size"]),
            "ham_count": int(r["ham_count"]),
            "spam_count": int(r["spam_count"]),
            "majority_label": str(r["majority_label"]),
            "purity": float(r["purity"]),
            "spam_share": float(r["spam_share"]),
            "top_terms": [t.strip() for t in str(r["top_terms"]).split(",") if t.strip()],
        }
        for _, r in profiles_df.iterrows()
    }

    default_label = str(y_train.value_counts().idxmax())
    y_pred_test = np.array([cluster_mapping.get(int(c), default_label) for c in deploy_te_clusters])

    # Save CSV results
    ordered_cols = [
        "method",
        "parameters",
        "preprocessing",
        "n_clusters_found",
        "noise_ratio",
        "inertia",
        "silhouette",
        "davies_bouldin",
        "ari",
        "nmi",
        "purity",
        "train_accuracy",
        "train_f1",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "fit_seconds",
    ]
    results_sorted = results_df.sort_values(["ari", "purity"], ascending=False).reset_index(drop=True)
    results_sorted[ordered_cols].round(4).to_csv(RESULTS_DIR / "unsupervised_results.csv", index=False)

    kmeans_sweep = results_df[results_df["method"] == "K-Means"].sort_values(["preprocessing", "k"])
    kmeans_sweep[ordered_cols].round(4).to_csv(RESULTS_DIR / "kmeans_k_sweep.csv", index=False)

    ablation_cols = [
        "n_components",
        "explained_variance",
        "inertia",
        "silhouette",
        "davies_bouldin",
        "ari",
        "nmi",
        "purity",
        "test_accuracy",
        "test_f1",
    ]
    ablation_df[ablation_cols].round(4).to_csv(RESULTS_DIR / "svd_components_sweep.csv", index=False)
    comp_df.round(4).to_csv(RESULTS_DIR / "comparison_with_supervised.csv", index=False)
    profiles_df.to_csv(RESULTS_DIR / "cluster_profiles.csv", index=False)

    # Generate plots
    plot_kmeans_elbow_silhouette(
        kmeans_sweep, deploy_k, PLOTS_DIR / "kmeans_elbow_silhouette.png"
    )
    plot_preprocessing_comparison(results_df, PLOTS_DIR / "preprocessing_comparison.png")
    plot_hierarchical_analysis(
        results_df,
        artifacts["Z_train_tfidf_svd_50_l2"],
        PLOTS_DIR / "hierarchical_comparison.png",
    )
    plot_svd_ablation(ablation_df, PLOTS_DIR / "svd_components_ablation.png")
    cm = plot_cluster_projection_and_cm(
        Z_train_deploy,
        deploy_tr_clusters,
        y_train,
        y_test,
        y_pred_test,
        cluster_mapping,
        f"K-Means (k={deploy_k}, {deploy_prep_ver})",
        PLOTS_DIR / "cluster_projection_2d.png",
    )
    plot_supervised_vs_unsupervised(comp_df, PLOTS_DIR / "supervised_vs_unsupervised.png")

    tn, fp, fn, tp = cm.ravel()
    trained_at = datetime.now().isoformat(timespec="seconds")

    # Persist deployment model bundle & JSON metadata
    metadata = {
        "model_name": f"K-Means (k={deploy_k}) + {deploy_prep_ver}",
        "algorithm": "K-Means",
        "parameters": str(best_km_row["parameters"]),
        "preprocessing": deploy_prep_ver,
        "preprocessing_description": PREPROCESSING_DESCRIPTIONS[deploy_prep_ver],
        "selection_rule": (
            "Best full-coverage clustering pipeline ranked by post-hoc training-split ARI & Purity "
            "(labels withheld during fitting; hold-out test split untouched during selection)"
        ),
        "trained_at": trained_at,
        "dataset_size": int(len(df)),
        "class_distribution": class_counts,
        "train_size": int(len(X_train_clean)),
        "test_size": int(len(X_test_clean)),
        "n_clusters": deploy_k,
        "cluster_to_label": cluster_mapping,
        "cluster_profiles": cluster_stats,
        "internal_metrics": {
            "inertia": float(best_km_row["inertia"]),
            "silhouette": float(best_km_row["silhouette"]),
            "davies_bouldin": float(best_km_row["davies_bouldin"]),
        },
        "external_metrics_train": {
            "ari": float(best_km_row["ari"]),
            "nmi": float(best_km_row["nmi"]),
            "purity": float(best_km_row["purity"]),
            "accuracy": float(best_km_row["train_accuracy"]),
            "f1": float(best_km_row["train_f1"]),
        },
        "test_mapped": {
            "accuracy": float(best_km_row["test_accuracy"]),
            "precision": float(best_km_row["test_precision"]),
            "recall": float(best_km_row["test_recall"]),
            "f1": float(best_km_row["test_f1"]),
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    bundle = {
        "preprocessor": deploy_preprocessor,
        "clusterer": deploy_model,
        "cluster_to_label": cluster_mapping,
        "cluster_stats": cluster_stats,
        "default_label": default_label,
        "metadata": metadata,
    }
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    best_info_text = f"""Email Spam Detection - Selected Unsupervised Model
==================================================
Selected model      : {metadata['model_name']}
Overall best table  : {best_method} ({best_row['parameters']}, {best_prep})
Selection rule      : {metadata['selection_rule']}
Trained at          : {trained_at}

Dataset             : {len(df)} emails (ham={class_counts['ham']}, spam={class_counts['spam']})
Train / test sizes  : {len(X_train_clean)} / {len(X_test_clean)} (stratified 80/20, random_state={RANDOM_STATE})

Internal clustering metrics (training split)
  Inertia           : {best_km_row['inertia']:.2f}
  Silhouette        : {best_km_row['silhouette']:.4f}
  Davies-Bouldin    : {best_km_row['davies_bouldin']:.4f}

External clustering metrics (training split, labels used post-hoc only)
  ARI               : {best_km_row['ari']:.4f}
  NMI               : {best_km_row['nmi']:.4f}
  Purity            : {best_km_row['purity']:.4f}

Hold-out test performance (majority label mapped from training clusters)
  Accuracy          : {best_km_row['test_accuracy']:.4f}
  Precision (spam)  : {best_km_row['test_precision']:.4f}
  Recall    (spam)  : {best_km_row['test_recall']:.4f}
  F1        (spam)  : {best_km_row['test_f1']:.4f}
  Confusion matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}

Cluster mapping     : {cluster_mapping}
Saved bundle        : {MODEL_PATH.relative_to(PROJECT_ROOT)}
"""
    BEST_INFO_PATH.write_text(best_info_text, encoding="utf-8")

    # Auto-generate results_summary.md inside unsupervised/results/
    summary_md = f"""# Unsupervised Learning Experimental Results (Auto-Generated)

Generated on **{trained_at}** by `unsupervised/train_clustering.py`.

## Protocol

- Dataset: **{len(df)} emails** (ham = {class_counts['ham']}, spam = {class_counts['spam']})
- Shared base cleaning: `prepare_data.py` (header/HTML stripping, deduplication) + `base_clean_text` (lowercasing, `ENGLISH_STOP_WORDS` removal)
- Split: **stratified 80/20** (`random_state={RANDOM_STATE}`, train = **{len(X_train_clean)}**, test = **{len(X_test_clean)}** — identical to `train_models.py`)
- Labels withheld during preprocessing and clustering; used only post-hoc for ARI/NMI/Purity and training-cluster majority mapping.

## Top 15 Unsupervised Runs (sorted by ARI)

{markdown_table(results_sorted.head(15), ["method", "parameters", "preprocessing", "silhouette", "davies_bouldin", "ari", "nmi", "purity", "test_accuracy", "test_f1"])}

## K-Means Sweep on `tfidf_svd_50_l2` (k = 2..10)

{markdown_table(kmeans_sweep[kmeans_sweep["preprocessing"] == "tfidf_svd_50_l2"], ["parameters", "inertia", "silhouette", "davies_bouldin", "ari", "nmi", "purity", "test_accuracy", "test_f1"])}

## SVD Dimensionality Ablation (`K-Means k=3, L2-normalized`)

{markdown_table(ablation_df, ablation_cols)}

## Selected Cluster Profiles (`{metadata['model_name']}`)

{markdown_table(profiles_df, ["cluster_id", "size", "ham_count", "spam_count", "majority_label", "purity", "top_terms"])}

## Unsupervised vs Supervised Comparison (Same 544 Hold-Out Emails)

{markdown_table(comp_df, ["approach", "model", "preprocessing", "silhouette", "ari", "purity", "test_accuracy", "test_precision", "test_recall", "test_f1"])}
"""
    (RESULTS_DIR / "results_summary.md").write_text(summary_md, encoding="utf-8")

    print("\n" + "=" * 78)
    print("SELECTED DEPLOYMENT MODEL")
    print("=" * 78)
    print(best_info_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
