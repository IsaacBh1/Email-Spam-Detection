#!/usr/bin/env python3
"""Streamlit inspection & debugging UI for the Unsupervised Email Spam Clustering module.

Reuses the exact structure, visual theme, sidebar metrics, and 3-tab workflow of
the root ``app.py`` so unsupervised clustering experiments and live predictions can
be inspected in the same way without altering Member 1's shared files.

Run from the repository root (Email-Spam-Detection):
    streamlit run unsupervised/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from unsupervised.predict import load_unsupervised_model, predict_email  # noqa: E402

UNSUPERVISED_DIR = Path(__file__).resolve().parent
MODEL_PATH = UNSUPERVISED_DIR / "models" / "best_unsupervised_pipeline.joblib"
METRICS_PATH = UNSUPERVISED_DIR / "models" / "unsupervised_metrics.json"
RESULTS_PATH = UNSUPERVISED_DIR / "results" / "unsupervised_results.csv"
KMEANS_SWEEP_PATH = UNSUPERVISED_DIR / "results" / "kmeans_k_sweep.csv"
COMPARISON_PATH = UNSUPERVISED_DIR / "results" / "comparison_with_supervised.csv"
PROFILES_PATH = UNSUPERVISED_DIR / "results" / "cluster_profiles.csv"
PLOTS_DIR = UNSUPERVISED_DIR / "plots"

EXAMPLES = {
    "spam": """Subject: CONGRATULATIONS!!! You have WON $1,000,000

Dear lucky winner,

You have been selected to receive a cash prize of $1,000,000.
Click here to claim your reward now: http://bit.ly/free-money
Provide your bank account details and credit card number to receive the prize.
Act now, this offer expires in 24 hours!

Regards,
Prize Department""",
    "ham": """Subject: Re: kernel patch for the network driver

Hi all,

The new kernel patch is in the git tree.
I tested it on my machine and the network driver works fine now.
Thanks for the report.

Alan""",
}

st.set_page_config(
    page_title="Email Spam Detection · Unsupervised",
    page_icon="📧",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
        .verdict-spam { color: #b42318; }
        .verdict-ham { color: #067647; }
        div[data-testid="stMetricValue"] { font-size: 1.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the clustering pipeline ...")
def cached_bundle():
    return load_unsupervised_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_table(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def set_example(kind: str) -> None:
    st.session_state.email_text = EXAMPLES[kind]


def clear_text() -> None:
    st.session_state.email_text = ""


# ---------------------------------------------------------------------------
# Sidebar (mirrors root app.py)
# ---------------------------------------------------------------------------
metrics = load_metrics()

with st.sidebar:
    st.header("📧 Spam Clustering")
    st.caption("Unsupervised · TF-IDF + SVD + L2 · SpamAssassin corpus")

    if metrics:
        st.subheader("Selected model")
        st.write(f"**{metrics['model_name']}**")
        col_a, col_b = st.columns(2)
        col_a.metric("Purity", f"{metrics['external_metrics_train']['purity']:.3f}")
        col_b.metric("ARI", f"{metrics['external_metrics_train']['ari']:.3f}")
        col_a.metric("Test F1", f"{metrics['test_mapped']['f1']:.3f}")
        col_b.metric("Test acc.", f"{metrics['test_mapped']['accuracy']:.3f}")

        st.divider()
        st.subheader("Dataset")
        distribution = metrics.get("class_distribution", {})
        st.write(
            f"{metrics.get('dataset_size', 0)} emails  \n"
            f"ham: {distribution.get('ham', 0)} · spam: {distribution.get('spam', 0)}"
        )
        st.caption(
            f"Train {metrics.get('train_size', 0)} / test {metrics.get('test_size', 0)} "
            "(stratified 80/20; labels withheld during clustering)"
        )
        st.caption(f"Trained: {metrics.get('trained_at', 'unknown')}")

    st.divider()
    st.caption(
        "Unsupervised inspection UI built on the same layout as the main app. "
        "Clusters are discovered without labels, then mapped to spam/ham using "
        "training-cluster majority labels."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Email Spam Detection (Unsupervised)")
st.write(
    "Paste the content of an email below. The pipeline cleans the text, extracts "
    "**TF-IDF + TruncatedSVD + L2** vectors, assigns the nearest **K-Means cluster**, "
    "and returns that cluster's training majority label (**spam** or **ham**)."
)

tab_classify, tab_experiments, tab_how = st.tabs(
    ["🔎 Classify an email", "📊 Experiments & results", "🧠 How it works"]
)

# ---------------------------------------------------------------------------
# Tab 1 - live cluster assignment & inspection
# ---------------------------------------------------------------------------
with tab_classify:
    if not MODEL_PATH.exists():
        st.error(
            "**Unsupervised model not found.** Run the clustering pipeline first:\n\n"
            "```bash\npython download_data.py\npython prepare_data.py\n"
            "python -m unsupervised.train_clustering\n```"
        )
        st.stop()

    bundle = cached_bundle()

    st.text_area(
        "Email content",
        key="email_text",
        height=260,
        placeholder="Subject: ...\n\nPaste the email body here ...",
        help="Subject and body are cleaned with the same base rules as prepare_data.py.",
    )

    button_col, spam_col, ham_col, clear_col, _ = st.columns([1.4, 1, 1, 0.9, 2.2])
    analyze = button_col.button("Analyze email", type="primary", width="stretch")
    spam_col.button("Load spam example", on_click=set_example, args=("spam",), width="stretch")
    ham_col.button("Load ham example", on_click=set_example, args=("ham",), width="stretch")
    clear_col.button("Clear", on_click=clear_text, width="stretch")

    if analyze:
        text = st.session_state.get("email_text", "").strip()
        if not text:
            st.warning("Please type or paste an email first.")
        else:
            try:
                result = predict_email(text=text, model_bundle=bundle)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.divider()
                result_col, detail_col = st.columns([1.1, 1.9])

                with result_col:
                    if result["label"] == "spam":
                        st.error("🚨 **SPAM**\n\nAssigned to a spam-majority cluster.")
                    else:
                        st.success("✅ **HAM**\n\nAssigned to a ham-majority cluster.")

                    st.metric("Assigned cluster", f"Cluster {result['cluster_id']}")
                    st.metric(
                        "Cluster majority purity",
                        f"{result['cluster_label_purity']:.1%}",
                    )
                    st.progress(float(result["cluster_spam_share"]))
                    st.caption(
                        f"Cluster {result['cluster_id']} training composition: "
                        f"{result['cluster_spam_share']:.1%} spam / "
                        f"{result['cluster_ham_share']:.1%} ham."
                    )

                with detail_col:
                    st.subheader("Why was it placed in this cluster?")
                    cluster_rows = []
                    for cid_str, profile in (metrics or {}).get("cluster_profiles", {}).items():
                        cid = int(cid_str)
                        cluster_rows.append(
                            {
                                "cluster": f"Cluster {cid}",
                                "majority_label": profile["majority_label"],
                                "distance": result["cluster_distances"].get(cid, 0.0),
                                "affinity": result["cluster_affinities"].get(cid, 0.0),
                                "train_purity": profile["purity"],
                            }
                        )
                    if cluster_rows:
                        st.dataframe(
                            pd.DataFrame(cluster_rows).style.format(
                                {
                                    "distance": "{:.4f}",
                                    "affinity": "{:.3f}",
                                    "train_purity": "{:.3f}",
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )

                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Top TF-IDF tokens in this email**")
                        if result["email_top_terms"]:
                            st.dataframe(
                                pd.DataFrame(result["email_top_terms"]).style.format(
                                    {"tfidf": "{:.4f}"}
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.write("None found.")

                    with right:
                        st.markdown(f"**Top terms of Cluster {result['cluster_id']}**")
                        matching = set(result["matching_cluster_terms"])
                        term_rows = [
                            {
                                "term": t,
                                "in_email": "yes" if t in matching else "no",
                            }
                            for t in result["cluster_top_terms"][:10]
                        ]
                        st.dataframe(
                            pd.DataFrame(term_rows),
                            hide_index=True,
                            width="stretch",
                        )

                    with st.expander("Full cluster prediction payload"):
                        st.json(result)

# ---------------------------------------------------------------------------
# Tab 2 - experiments & plots
# ---------------------------------------------------------------------------
with tab_experiments:
    comp_df = load_table(COMPARISON_PATH)
    kmeans_df = load_table(KMEANS_SWEEP_PATH)
    all_df = load_table(RESULTS_PATH)
    profiles_df = load_table(PROFILES_PATH)

    st.subheader("Supervised Naive Bayes vs Unsupervised Clustering (same 544 test emails)")
    if comp_df is not None:
        st.dataframe(
            comp_df.style.format(
                {
                    "silhouette": "{:.4f}",
                    "ari": "{:.4f}",
                    "purity": "{:.4f}",
                    "test_accuracy": "{:.4f}",
                    "test_precision": "{:.4f}",
                    "test_recall": "{:.4f}",
                    "test_f1": "{:.4f}",
                },
                na_rep="—",
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("Run `python -m unsupervised.train_clustering` to generate results.")

    img_path = PLOTS_DIR / "supervised_vs_unsupervised.png"
    if img_path.exists():
        st.image(str(img_path), caption="Hold-out Test F1: Supervised vs Unsupervised", width="stretch")

    st.divider()
    st.subheader("With vs without clustering preprocessing (raw TF-IDF vs TF-IDF + SVD + L2)")
    col_p1, col_p2 = st.columns(2)
    for col, fname, caption in (
        (col_p1, "preprocessing_comparison.png", "Raw TF-IDF vs TF-IDF+SVD vs TF-IDF+SVD+L2"),
        (col_p2, "svd_components_ablation.png", "SVD dimensionality ablation (10..150 components)"),
    ):
        p = PLOTS_DIR / fname
        if p.exists():
            col.image(str(p), caption=caption, width="stretch")

    st.divider()
    st.subheader("K-Means parameter selection (k = 2..10)")
    if kmeans_df is not None:
        prep_choice = st.selectbox(
            "Filter K-Means table by preprocessing version",
            options=["tfidf_svd_50_l2", "tfidf_svd_50", "raw_tfidf", "All"],
            index=0,
        )
        view_km = (
            kmeans_df
            if prep_choice == "All"
            else kmeans_df[kmeans_df["preprocessing"] == prep_choice]
        )
        st.dataframe(
            view_km[
                [
                    "parameters",
                    "preprocessing",
                    "inertia",
                    "silhouette",
                    "davies_bouldin",
                    "ari",
                    "nmi",
                    "purity",
                    "test_accuracy",
                    "test_f1",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
    elbow_path = PLOTS_DIR / "kmeans_elbow_silhouette.png"
    if elbow_path.exists():
        st.image(str(elbow_path), caption="Elbow, Silhouette, and Davies-Bouldin curves (k = 2..10)", width="stretch")

    st.divider()
    st.subheader("Cluster profiles & 2-D visualization")
    if profiles_df is not None:
        st.dataframe(profiles_df, hide_index=True, width="stretch")
    for fname, caption in (
        ("cluster_projection_2d.png", "Discovered clusters vs true labels & test confusion matrix"),
        ("hierarchical_comparison.png", "Agglomerative linkages (ward, average, complete) & Ward dendrogram"),
    ):
        p = PLOTS_DIR / fname
        if p.exists():
            st.image(str(p), caption=caption, width="stretch")

    st.divider()
    st.subheader("All unsupervised experiments")
    if all_df is not None:
        f_col1, f_col2 = st.columns(2)
        methods = f_col1.multiselect(
            "Methods",
            options=sorted(all_df["method"].unique()),
            default=sorted(all_df["method"].unique()),
        )
        preps = f_col2.multiselect(
            "Preprocessing versions",
            options=sorted(all_df["preprocessing"].unique()),
            default=sorted(all_df["preprocessing"].unique()),
        )
        filtered = all_df[all_df["method"].isin(methods) & all_df["preprocessing"].isin(preps)]
        st.dataframe(filtered, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 - explanation
# ---------------------------------------------------------------------------
with tab_how:
    st.subheader("Unsupervised pipeline overview")
    st.markdown(
        """
        1. **Shared base cleaning** — Starts from `data/emails.csv` built by `prepare_data.py`
           (MIME header stripping, HTML-to-text, deduplication), then applies lowercasing and
           `ENGLISH_STOP_WORDS` removal (`unsupervised/preprocessing.py`).
        2. **Feature representations compared**:
           - `raw_tfidf`: 10,000-dim L2-normalized TF-IDF (no dimensionality reduction).
           - `tfidf_svd_50`: 20,000-dim sublinear TF-IDF reduced to 50 components via `TruncatedSVD`.
           - `tfidf_svd_50_l2`: same 50-dim `TruncatedSVD` followed by L2 unit normalization so
             Euclidean distance matches cosine distance.
        3. **Clustering without labels** — Labels (`spam`/`ham`) are removed before fitting
           K-Means (`k=2..10`), Agglomerative Clustering (`ward`, `average`, `complete`),
           Gaussian Mixture (`diag`), and DBSCAN (`eps`, `min_samples`).
        4. **Evaluation & mapping** — Internal quality uses Silhouette and Davies-Bouldin;
           external agreement uses ARI, NMI, and Purity. Each cluster is mapped to its
           training-split majority label to compare Accuracy, Precision, Recall, and F1 on
           the exact same 544 hold-out test emails as Member 1's Naive Bayes models.
        """
    )

    st.subheader("Why does k = 3 outperform k = 2?")
    st.markdown(
        """
        In SpamAssassin (`easy_ham_2` + `spam_2`), legitimate emails come from two distinct
        mailing-list communities (`linux`/`ilug` and `sourceforge`/`razor`). With `k = 2`,
        one ham community merges with spam; with `k = 3`, K-Means isolates all three natural
        groups (`Cluster 0` = sourceforge/razor ham, `Cluster 1` = linux/ilug ham,
        `Cluster 2` = commercial spam), raising purity from **66.1%** to **94.5%** and
        hold-out test F1 from **0.7357** to **0.9237** without using a single label during training.
        """
    )

st.divider()
st.caption(
    "Email Spam Detection · Unsupervised Clustering · "
    "SpamAssassin corpus · scikit-learn · Streamlit"
)
