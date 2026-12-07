# Handoff Guide for Islam (Member 3) — Unsupervised Learning Component

This guide documents everything added in `unsupervised/` for the **Email Spam Detection** project (Machine Learning & Data Mining, ESI-SBA), so you can integrate the unsupervised model into the final application, copy the verified metrics and plots into the report, and prepare the 10–12 minute presentation.

All existing supervised files created by Member 1 (`train_models.py`, `app.py`, `webapp/`, `prepare_data.py`, `models/`, `reports/`) were left completely untouched.

---

## 1. Where Everything Lives (Files & Saved Models)

### New folder: `unsupervised/`
| Path | Purpose |
| --- | --- |
| `unsupervised/__init__.py` | Package entry point exporting `load_unsupervised_model` and `predict_email` |
| `unsupervised/preprocessing.py` | Shared base cleaning (`base_clean_text`, `format_email_input`), dataset split (`load_dataset`, `split_dataset`), and preprocessing factories (`raw_tfidf`, `tfidf_svd_50`, `tfidf_svd_50_l2`) |
| `unsupervised/train_clustering.py` | Full runnable experiment script (K-Means, Agglomerative, Gaussian Mixture, DBSCAN, SVD ablation, supervised comparison, plots, and model persistence) |
| `unsupervised/predict.py` | Deployment hook (`predict_email`, `load_unsupervised_model`) + CLI predictor |
| `unsupervised/app.py` | Standalone Streamlit debugging/inspection UI mirroring the root `app.py` layout |

### Saved model artifacts (`unsupervised/models/`)
| File | Contents |
| --- | --- |
| `unsupervised/models/best_unsupervised_pipeline.joblib` | Fitted `joblib` dictionary containing `preprocessor` (`TfidfVectorizer` + `TruncatedSVD(50)` + `Normalizer(l2)`), fitted `clusterer` (`KMeans(k=3)`), `cluster_to_label` (`{0: 'ham', 1: 'ham', 2: 'spam'}`), `cluster_stats`, `default_label`, and `metadata` |
| `unsupervised/models/unsupervised_metrics.json` | Machine-readable metrics, cluster profiles, confusion matrix, and metadata |
| `unsupervised/models/best_model_info.txt` | Human-readable summary of the selected unsupervised pipeline |

### Generated tables & plots
- **Tables (`unsupervised/results/`)**:
  - `unsupervised/results/unsupervised_results.csv` — all 117 clustering runs across methods, parameters, and preprocessing versions
  - `unsupervised/results/kmeans_k_sweep.csv` — K-Means sweep for $k = 2..10$ across all 3 preprocessing versions
  - `unsupervised/results/svd_components_sweep.csv` — TruncatedSVD dimensionality ablation ($d \in \{10, 20, 50, 100, 150\}$)
  - `unsupervised/results/comparison_with_supervised.csv` — best per unsupervised family vs Member 1's supervised models on the exact same 544 hold-out test emails
  - `unsupervised/results/cluster_profiles.csv` — size, ham/spam breakdown, purity, and top TF-IDF terms per cluster
  - `unsupervised/results/results_summary.md` — consolidated markdown summary
- **Figures (`unsupervised/plots/`)**:
  - `unsupervised/plots/kmeans_elbow_silhouette.png` — Inertia (elbow), Silhouette, and Davies-Bouldin vs $K$ ($k = 2..10$)
  - `unsupervised/plots/preprocessing_comparison.png` — With vs without clustering preprocessing (`raw_tfidf` vs `tfidf_svd_50` vs `tfidf_svd_50_l2`)
  - `unsupervised/plots/hierarchical_comparison.png` — Linkage comparison (`ward`, `average`, `complete`) + Ward dendrogram
  - `unsupervised/plots/svd_components_ablation.png` — Explained variance and clustering scores vs SVD dimension count
  - `unsupervised/plots/cluster_projection_2d.png` — 2-D cluster scatter vs true labels + hold-out test confusion matrix
  - `unsupervised/plots/supervised_vs_unsupervised.png` — Hold-out Test F1 comparison bar chart

---

## 2. How to Call the Unsupervised Model from the Application

### Option A — Direct Python call (recommended for Streamlit `app.py` or Flask `webapp/server.py`)
Import `predict_email` from `unsupervised.predict` (when running from the `Email-Spam-Detection` root directory):

```python
from unsupervised.predict import predict_email

# Raises ValueError if the input is empty or leaves no usable tokens after cleaning.
result = predict_email(
    subject="CONGRATULATIONS!!! You have WON $1,000,000",
    text="Click here to claim your free prize now!",
)
```

If you want to pass a single combined string (like `app.py` does from its single text area), just omit `subject`:

```python
result = predict_email(text=raw_email_text)
```

#### Return dictionary schema (`result`)
```python
{
    "label": "spam",                    # Mapped majority label of the assigned cluster ("spam" or "ham")
    "cluster_id": 2,                    # Predicted K-Means cluster ID (0, 1, or 2)
    "cluster_label_purity": 0.9738,     # Majority class fraction in this training cluster (confidence proxy)
    "cluster_spam_share": 0.9738,       # Fraction of training emails in this cluster that were spam
    "cluster_ham_share": 0.0262,        # Fraction of training emails in this cluster that were ham
    "cluster_distances": {0: 1.0812, 1: 1.2227, 2: 0.8071},   # Euclidean distance in L2-SVD space to each centroid
    "cluster_affinities": {0: 0.2141, 1: 0.1215, 2: 0.6644},  # Softmax(-4 * distance) across clusters
    "cluster_top_terms": ["click", "free", "email", "com", "removed", "credit", "remove", "home", ...],
    "matching_cluster_terms": ["click", "free", "credit"],     # Overlap between email & cluster top terms
    "email_top_terms": [{"token": "prize", "tfidf": 0.412}, ...],
    "characters": 90,
    "words": 10,
    "model": {
        "model_name": "K-Means (k=3) + tfidf_svd_50_l2",
        "algorithm": "K-Means",
        "preprocessing": "tfidf_svd_50_l2",
        "n_clusters": 3,
        "trained_at": "2026-12-05T03:27:36",
        "test_f1": 0.9278752436647173,
        "test_accuracy": 0.9319852941176471,
    },
}
```

### Option B — Wiring into the two existing UI entry points
Note that Member 1 created **two** UI entry points in the project:
1. **Streamlit (`app.py`)** — You can add a model selector (`st.radio("Model", ["Supervised (Naive Bayes)", "Unsupervised (K-Means)"])`) in Tab 1 and route to `predict_email(text=text)`, displaying `result["label"]`, `Cluster {result["cluster_id"]}`, `result["cluster_label_purity"]`, and `result["matching_cluster_terms"]`. You can also test our standalone mirror right now with:
   ```bash
   streamlit run unsupervised/app.py
   ```
2. **Flask + HTML/CSS/JS (`webapp/server.py`)** — In `/api/predict`, if the request JSON includes `"mode": "unsupervised"`, call `predict_email(text=body, subject=subject)` and map `"spam_probability": res["cluster_spam_share"]`, `"ham_probability": res["cluster_ham_share"]` (while catching `ValueError` as HTTP `400` and `FileNotFoundError` as HTTP `503`).

### Option C — Command line check
```bash
python -m unsupervised.predict --subject "Free prize" "Click here to claim your reward"
```

---

## 3. Final Comparison Table & Best Result

### Protocol
- **Dataset**: 2,716 deduplicated emails (`ham` = 1,389, `spam` = 1,327) from `data/emails.csv`
- **Split**: exact same stratified 80/20 split (`random_state=42`) as `train_models.py` → **2,172 training** / **544 hold-out test**
- **Leakage prevention**: labels were removed before preprocessing (`TfidfVectorizer`, `TruncatedSVD`, `Normalizer`) and clustering (`KMeans`, `AgglomerativeClustering`, `GaussianMixture`, `DBSCAN`). Labels were used **only post-hoc** to compute ARI/NMI/Purity and to map each training cluster to its majority label before evaluating on the untouched 544 test emails.

### Best Unsupervised Model
- **Selected model**: **`K-Means (k=3) + tfidf_svd_50_l2`** (`TF-IDF 20k, sublinear TF, min_df=2, max_df=0.95` → `TruncatedSVD(50)` → `Normalizer(l2)`)
- **Internal metrics (training split)**: Inertia = `1489.81`, Silhouette = `0.1137`, Davies-Bouldin = `3.0148`
- **External metrics (training split)**: **ARI = `0.5923`**, **NMI = `0.5701`**, **Purity = `0.9438`** (94.38%)
- **Hold-out test performance (544 emails via training-cluster majority mapping)**:
  - **Accuracy = `0.9320`** (93.20%)
  - **Precision (spam) = `0.9636`**
  - **Recall (spam) = `0.8947`**
  - **F1 (spam) = `0.9279`**
  - **Confusion matrix**: `TN = 269, FP = 9, FN = 28, TP = 238`
- **Discovered cluster profiles (`k = 3`)**:
  - **Cluster 0 → `ham`** (789 emails: 701 ham, 88 spam; purity `0.8885`; top terms: `net, com, lists, http, listinfo, sourceforge, razor, rpm, list, spamassassin`)
  - **Cluster 1 → `ham`** (392 emails: 384 ham, 8 spam; purity `0.9796`; top terms: `linux, ilug, irish, maintainer, listmaster, subscription, group, users, www, information`)
  - **Cluster 2 → `spam`** (991 emails: 26 ham, 965 spam; purity `0.9738`; top terms: `click, free, email, com, removed, credit, remove, home, receive, business`)

### Unified Comparison Table (Best per Family vs Supervised Naive Bayes on the Same 544 Test Emails)
*(Source: `unsupervised/results/comparison_with_supervised.csv`)*

| Approach | Model | Preprocessing | Silhouette | ARI | Purity | Test Acc | Test Prec | Test Rec | Test F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Supervised** | **E7 TF-IDF + LogisticRegression** | TF-IDF (20k) + stopwords | — | — | — | **0.9853** | 0.9886 | **0.9812** | **0.9849** |
| **Supervised** | **E2 TF-IDF + MultinomialNB** *(selected)* | TF-IDF (20k) | — | — | — | 0.9835 | 0.9923 | 0.9737 | 0.9829 |
| Supervised | E1 CountVectorizer + MultinomialNB | CountVectorizer (20k) | — | — | — | 0.9798 | 0.9923 | 0.9662 | 0.9790 |
| Supervised | E6 TF-IDF + BernoulliNB | TF-IDF (20k) + stopwords, binarized | — | — | — | 0.9485 | 0.9722 | 0.9211 | 0.9459 |
| **Unsupervised** | **K-Means (k=3, n_init=10)** *(selected)* | **`tfidf_svd_50_l2`** | 0.1137 | **0.5923** | **0.9438** | **0.9320** | **0.9636** | 0.8947 | **0.9279** |
| Unsupervised | Agglomerative (complete, k=5) | `raw_tfidf` | 0.0068 | 0.4044 | 0.8485 | 0.9118 | 0.9467 | 0.8684 | 0.9059 |
| Unsupervised | Agglomerative (ward, k=4) | `tfidf_svd_50_l2` | 0.1305 | 0.3759 | 0.8785 | 0.8805 | 0.8681 | 0.8910 | 0.8794 |
| Unsupervised | DBSCAN (eps=0.5, min_samples=10) | `tfidf_svd_50_l2` | 0.4154* | 0.1349 | 0.8453 | 0.8676 | 0.8050 | 0.9624 | 0.8767 |
| Unsupervised | Gaussian Mixture (k=4, cov=diag) | `raw_tfidf` | 0.0229 | 0.3556 | 0.8642 | 0.8621 | 0.9848 | 0.7293 | 0.8380 |
| Unsupervised (no SVD) | K-Means (k=3, n_init=10) | `raw_tfidf` | 0.0216 | 0.1653 | 0.7343 | 0.7426 | 0.6694 | 0.9361 | 0.7806 |

*\*Note on DBSCAN: `eps=0.5, min_samples=10` discovers 30 dense micro-clusters while labeling **46.5%** of training emails as noise (`-1`). Silhouette `0.4154` is computed only on the 53.5% non-noise points, so it is not directly comparable to full-coverage methods.*

### Preprocessing Ablation ("With vs Without Clustering Preprocessing")
From `unsupervised/results/kmeans_k_sweep.csv` at $k = 3$:
- **`raw_tfidf` (no SVD, 10,000 dims)**: Silhouette = `0.0216`, DBI = `5.2226`, ARI = `0.1653`, Purity = `0.7343`, Test F1 = `0.7806`.
- **`tfidf_svd_50` (SVD-50, unnormalized)**: Silhouette = `0.0767`, DBI = `2.1886`, ARI = `0.1225`, Purity = `0.6897`, Test F1 = `0.7346`.
- **`tfidf_svd_50_l2` (TF-IDF + SVD-50 + post-SVD L2 norm)**: Silhouette = `0.1137`, DBI = `3.0148`, ARI = **`0.5923`**, Purity = **`0.9438`**, Test F1 = **`0.9279`**.

---

## 4. Short Explanations for the Report & Slides

You can adapt these concise paragraphs directly into the written report and presentation slides:

1. **Shared Base Cleaning**: Both supervised and unsupervised pipelines start from `data/emails.csv` generated by `prepare_data.py` (MIME parsing, Subject+body extraction, HTML-to-text conversion, control-character sanitization, and deduplication of 81 exact duplicates down to 2,716 unique emails). On top of that, `unsupervised/preprocessing.py` applies `base_clean_text()` (lowercasing, regex alphanumeric tokenization removing separator artifacts, and English stopword filtering via `ENGLISH_STOP_WORDS`).
2. **Why Unsupervised Needs Different Preprocessing than Naive Bayes**: Multinomial Naive Bayes operates directly on non-negative word counts or TF-IDF weights in 20,000 dimensions and cannot take negative inputs. By contrast, clustering algorithms rely on geometric distances (Euclidean / Ward variance / density radii) that suffer from the *curse of dimensionality* in 10,000+ sparse dimensions. Applying **TruncatedSVD (LSA, 50 components)** extracts dense latent topics (retaining 20.76% variance while filtering noise), and applying **post-SVD L2 normalization** maps all documents onto the unit hypersphere so Euclidean distance becomes equivalent to cosine distance ($||a - b||^2 = 2(1 - \cos(a, b))$). Without post-SVD L2 normalization (`tfidf_svd_50`), email length/energy distorts Euclidean distances (`ARI = 0.1225` at $k=3$); adding L2 normalization (`tfidf_svd_50_l2`) jumps `ARI` to `0.5923` and `Test F1` from `0.7806` to `0.9279`.
3. **K-Means ($k = 2..10$) — Key Finding on $k = 2$ vs $k = 3$**: Even though there are 2 target classes (`spam` and `ham`), $k = 2$ performs poorly (`ARI = 0.1034`, `Purity = 0.6611`, `Test F1 = 0.7357`) because SpamAssassin's `easy_ham_2` contains two distinct legitimate mailing-list communities (`linux`/`ilug` and `sourceforge`/`razor`). At $k = 3$ (the start of the elbow flattening), K-Means isolates all three natural text groups cleanly (`Purity = 94.38%`, `Test F1 = 0.9279`). Increasing $k$ further up to 10 slightly raises Silhouette (`0.1707` at $k=9$) by fragmenting sub-topics, while ARI peaks sharply at $k = 3$.
4. **Hierarchical Agglomerative Clustering (`ward`, `average`, `complete`; $k = 2..6$)**: `ward` linkage on `tfidf_svd_50_l2` captures clean balanced clusters (`ARI = 0.3759`, `Purity = 0.8785`, `Test F1 = 0.8794` at $k=4$), whereas `average` linkage suffers from chaining (producing tiny outlier clusters and one giant cluster, `ARI < 0.01`). Interestingly, `complete` linkage on `raw_tfidf` at $k=5$ achieved `ARI = 0.4044` and `Test F1 = 0.9059`, though it cannot natively predict unseen test emails without a centroid fallback.
5. **DBSCAN (`eps`, `min_samples`)**: Varying `eps` from `0.4` to `1.15` demonstrates why density-based clustering struggles with text embeddings: small radii treat 33%–99% of emails as noise, while larger radii (`eps >= 1.0` on SVD-50+L2) collapse all points into 1 giant cluster. At `eps = 0.5, min_samples = 10` on `tfidf_svd_50_l2`, it isolates 30 tight email campaigns (`Purity = 0.8453`), but discards `46.5%` of emails as noise.
6. **Gaussian Mixture Models (`cov=diag`, $k = 2..6$)**: Soft probabilistic clustering on `tfidf_svd_50_l2` reaches `ARI = 0.2992` / `Test F1 = 0.8588` at $k=4$ (and `ARI = 0.3556` / `Test F1 = 0.8380` on `raw_tfidf`), trailing spherical K-Means because unit-norm directional vectors are better modeled by cosine/spherical geometry than axis-aligned Gaussians.
7. **Evaluation Metrics Summary**:
   - *Internal* (no labels): **Inertia** (within-cluster sum of squares), **Silhouette** ($[-1, 1]$, cohesion vs separation), **Davies-Bouldin** ($\ge 0$, lower = more compact and separated).
   - *External* (labels used post-hoc only): **ARI** (chance-adjusted pair agreement), **NMI** (mutual information normalized to $[0, 1]$), **Purity** (majority-class fraction per cluster), plus **mapped Accuracy / Precision / Recall / F1** on the 544 test emails.

---

## 5. Limitations & Open Points

1. **Why Supervised Still Wins (98.3% vs 92.8% F1)**: Unsupervised clustering groups emails by overall *topic similarity*, not by the *spam/ham intent*. Subtle spam that mimics technical or business newsletters falls into Cluster 0 (`88` spam emails inside Cluster 0), resulting in higher false negatives (`FN = 28` vs `7` for MultinomialNB).
2. **Cluster-to-Label Mapping Needs Training Labels Post-Hoc**: While clustering itself is 100% label-free, converting cluster IDs (`0, 1, 2`) into `"ham"` / `"spam"` predictions for deployment requires a small labeled sample per cluster (here `y_train`).
3. **Transductive vs Inductive Prediction**: `AgglomerativeClustering` and `DBSCAN` have no native `.predict()` in scikit-learn; test evaluation used nearest training-cluster centroid (`NearestCentroid`) for Agglomerative and nearest core sample within `eps` for DBSCAN. K-Means natively supports fast `.predict()` on new emails.
4. **Dataset & Environment Notes (Important for Reproducibility)**:
   - `data/emails.csv` is git-ignored; anyone cloning the repo must run `python download_data.py` and `python prepare_data.py` before re-running `python -m unsupervised.train_clustering`. (The saved model `unsupervised/models/best_unsupervised_pipeline.joblib` IS ready to use immediately for inference.)
   - **Two UI entry points exist**: `app.py` (Streamlit) and `webapp/server.py` (Flask). Decide which one will be the primary live demo (or integrate into both).
   - **Environment packages**: At handoff time, `streamlit`, `flask`, `nltk`, and `tabulate` were not installed in the global Python environment; install `pip install -r requirements.txt` inside `.venv` before running `streamlit run unsupervised/app.py` or `webapp/server.py`.
   - **Duplicate K-Means preview in `train_models.py`**: Member 1's `train_models.py` already includes a basic `K = 2..4` raw TF-IDF K-Means snippet writing to `reports/kmeans_*`. Keep your report/app pointed at `unsupervised/` for the full unsupervised study so the two don't get confused.
