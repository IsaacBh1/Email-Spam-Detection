#!/usr/bin/env python3
"""Streamlit web application for the Email Spam Detection project.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
RESULTS_PATH = ROOT / "reports" / "supervised_results.csv"
KMEANS_PATH = ROOT / "reports" / "kmeans_results.csv"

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
    page_title="Email Spam Detection",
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


@st.cache_resource(show_spinner="Loading the trained model ...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_table(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def get_feature_weights(model):
    """Return (vectorizer, weights) where positive weights indicate SPAM."""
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
        weights = classifier.feature_log_prob_[spam_index] - classifier.feature_log_prob_[ham_index]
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


def explain_text(text: str, model, top_n: int = 8):
    """Find the tokens of this email that push the decision towards spam / ham."""
    vectorizer, weights = get_feature_weights(model)
    if vectorizer is None or weights is None:
        return [], []

    matrix = vectorizer.transform([text])
    names = np.asarray(vectorizer.get_feature_names_out())
    present = [(str(names[i]), float(weights[i])) for i in matrix.indices]
    spam_terms = sorted((p for p in present if p[1] > 0), key=lambda p: -p[1])[:top_n]
    ham_terms = sorted((p for p in present if p[1] < 0), key=lambda p: p[1])[:top_n]
    return spam_terms, ham_terms


def set_example(kind: str) -> None:
    st.session_state.email_text = EXAMPLES[kind]


def clear_text() -> None:
    st.session_state.email_text = ""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
metrics = load_metrics()

with st.sidebar:
    st.header("📧 Spam Detector")
    st.caption("Multinomial Naive Bayes · TF-IDF · SpamAssassin corpus")

    if metrics:
        st.subheader("Selected model")
        st.write(f"**{metrics['model_name']}**")
        col_a, col_b = st.columns(2)
        col_a.metric("Test F1", f"{metrics['test']['f1']:.3f}")
        col_b.metric("Test accuracy", f"{metrics['test']['accuracy']:.3f}")
        col_a.metric("CV F1", f"{metrics['cv']['f1']:.3f}")
        col_b.metric("ROC-AUC", f"{metrics['test']['roc_auc']:.3f}")

        st.divider()
        st.subheader("Dataset")
        distribution = metrics.get("class_distribution", {})
        st.write(
            f"{metrics.get('dataset_size', 0)} emails  \n"
            f"ham: {distribution.get('ham', 0)} · spam: {distribution.get('spam', 0)}"
        )
        st.caption(
            f"Train {metrics.get('train_size', 0)} / test {metrics.get('test_size', 0)} "
            f"(stratified 80/20)"
        )
        st.caption(f"Trained: {metrics.get('trained_at', 'unknown')}")

    st.divider()
    st.caption(
        "Demo model trained on the academic SpamAssassin dataset (2002–2003 mailing-list "
        "emails). Modern business emails can be out of domain, so treat the output as a "
        "teaching example, not a real email security filter."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Email Spam Detection")
st.write(
    "Paste the content of an email below. The model analyses the text with "
    "**TF-IDF features** and a **Multinomial Naive Bayes** classifier, then predicts "
    "whether it is **spam** or **ham** (legitimate)."
)

tab_classify, tab_experiments, tab_how = st.tabs(
    ["🔎 Classify an email", "📊 Experiments & results", "🧠 How it works"]
)

# ---------------------------------------------------------------------------
# Tab 1 - classification
# ---------------------------------------------------------------------------
with tab_classify:
    if not MODEL_PATH.exists():
        st.error(
            "**Model not found.** Run the pipeline first:\n\n"
            "```bash\npython download_data.py\npython prepare_data.py\npython train_models.py\n```"
        )
        st.stop()

    model = load_model()

    st.text_area(
        "Email content",
        key="email_text",
        height=260,
        placeholder="Subject: ...\n\nPaste the email body here ...",
        help="The subject line is useful too: the model was trained on subject + body.",
    )

    button_col, spam_col, ham_col, clear_col, spacer = st.columns([1.4, 1, 1, 0.9, 2.2])
    analyze = button_col.button("Analyze email", type="primary", width="stretch")
    spam_col.button("Load spam example", on_click=set_example, args=("spam",), width="stretch")
    ham_col.button("Load ham example", on_click=set_example, args=("ham",), width="stretch")
    clear_col.button("Clear", on_click=clear_text, width="stretch")

    if analyze:
        text = st.session_state.email_text.strip()
        if not text:
            st.warning("Please type or paste an email first.")
        else:
            classes = [str(c) for c in model.classes_]
            probabilities = model.predict_proba([text])[0]
            spam_probability = float(probabilities[classes.index("spam")])
            prediction = classes[int(np.argmax(probabilities))]

            st.divider()
            result_col, detail_col = st.columns([1.1, 1.9])

            with result_col:
                if prediction == "spam":
                    st.error("🚨 **SPAM**\n\nThis email looks unwanted or suspicious.")
                else:
                    st.success("✅ **HAM**\n\nThis email looks legitimate.")

                st.metric("Spam probability", f"{spam_probability:.1%}")
                st.progress(spam_probability)
                st.caption(
                    "The decision threshold is 50%: spam probability ≥ 0.5 → SPAM."
                )

            with detail_col:
                st.subheader("Why did the model decide that?")
                spam_terms, ham_terms = explain_text(text, model)

                if spam_terms or ham_terms:
                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Tokens pushing towards SPAM**")
                        if spam_terms:
                            st.dataframe(
                                pd.DataFrame(spam_terms, columns=["token", "weight"]).style.format(
                                    {"weight": "{:+.3f}"}
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.write("None found.")
                    with right:
                        st.markdown("**Tokens pushing towards HAM**")
                        if ham_terms:
                            st.dataframe(
                                pd.DataFrame(ham_terms, columns=["token", "weight"]).style.format(
                                    {"weight": "{:+.3f}"}
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.write("None found.")
                    st.caption(
                        "Weights are the learned log-probability difference between the spam "
                        "and ham classes for each token present in this email."
                    )
                else:
                    st.info("This model does not expose per-token weights.")

                with st.expander("Class probabilities"):
                    st.write(
                        {
                            label: f"{probability:.4f}"
                            for label, probability in zip(classes, probabilities)
                        }
                    )

# ---------------------------------------------------------------------------
# Tab 2 - experiments
# ---------------------------------------------------------------------------
with tab_experiments:
    results = load_table(RESULTS_PATH)
    kmeans = load_table(KMEANS_PATH)

    st.subheader("Supervised model comparison")
    if results is not None:
        display_columns = [
            "experiment",
            "cv_f1_mean",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
        ]
        st.dataframe(
            results[display_columns].style.format(
                {
                    "cv_f1_mean": "{:.4f}",
                    "test_accuracy": "{:.4f}",
                    "test_precision": "{:.4f}",
                    "test_recall": "{:.4f}",
                    "test_f1": "{:.4f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "cv_f1_mean = 5-fold cross-validation F1 on the training split; "
            "test_* = single evaluation on the 20% hold-out split."
        )
    else:
        st.info("Run `python train_models.py` to generate the results table.")

    image_col_a, image_col_b = st.columns(2)
    for column, filename, caption in (
        (image_col_a, "model_comparison.png", "CV F1 vs test F1"),
        (image_col_b, "confusion_matrix.png", "Confusion matrix of the selected model"),
        (image_col_a, "alpha_sweep.png", "Effect of the smoothing parameter alpha"),
        (image_col_b, "top_features.png", "Most informative spam/ham words"),
    ):
        path = ROOT / "reports" / filename
        if path.exists():
            column.image(str(path), caption=caption, width="stretch")

    st.divider()
    st.subheader("Unsupervised learning: K-Means")
    if kmeans is not None:
        st.dataframe(kmeans, hide_index=True, width="stretch")
        st.caption(
            "K-Means does not use labels. ARI, NMI and purity are computed afterwards "
            "to compare the discovered clusters with the true spam/ham labels."
        )
    for filename, caption in (
        ("kmeans_elbow.png", "Elbow and silhouette curves"),
        ("kmeans_clusters.png", "Clusters vs true labels (2-D SVD projection)"),
    ):
        path = ROOT / "reports" / filename
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 - explanation
# ---------------------------------------------------------------------------
with tab_how:
    st.subheader("Pipeline overview")
    st.markdown(
        """
        1. **Dataset** — SpamAssassin public corpus (`easy_ham_2` + `spam_2`), converted
           into a CSV with `text` and `label` columns.
        2. **Preprocessing** — lowercase, URL masking is handled by the vectorizer's
           tokenizer, English stopword removal, optional Porter stemming (experiment E5).
        3. **Feature extraction** — `TfidfVectorizer` turns each email into a sparse
           vector of weighted word frequencies (up to 20,000 features).
        4. **Classifier** — Multinomial Naive Bayes with Laplace smoothing (`alpha`).
        5. **Evaluation** — stratified 80/20 split, 5-fold cross-validation on the
           training split, then a single pass on the untouched test split.
        """
    )

    st.subheader("Bayes' theorem behind the classifier")
    st.latex(r"P(C \mid X) = \frac{P(X \mid C)\,P(C)}{P(X)}")
    st.markdown(
        """
        - **C** is the class (`spam` or `ham`) and **X** is the email's feature vector.
        - **P(C)** is the prior probability of the class.
        - **P(X | C)** is the likelihood of the words given the class.
        - The "naive" assumption is that words are conditionally independent given the class.
        - The classifier picks the class with the highest posterior probability.

        **Alpha (Laplace smoothing)** prevents zero probabilities for words that never
        appeared in a class during training. The project compares `alpha = 0.1, 0.5, 1.0, 2.0`.
        """
    )

    st.subheader("Why both supervised and unsupervised learning?")
    st.markdown(
        """
        - **Supervised** (Naive Bayes, Logistic Regression): learns from labelled emails
          and predicts spam/ham.
        - **Unsupervised** (K-Means): discovers groups of similar emails without using
          labels, which shows whether the text has natural structure. The clusters are
          compared to the true labels with ARI, NMI and purity.
        """
    )

    st.warning(
        "Academic project only. Real spam filtering needs much larger, more recent and "
        "carefully validated datasets, plus regular retraining."
    )

st.divider()
st.caption(
    "Email Spam Detection · Data Mining project · "
    "SpamAssassin corpus · scikit-learn · Streamlit"
)
