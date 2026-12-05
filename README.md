# Email Spam Detection Using Naive Bayes

A complete, reproducible Data Mining project that classifies an email as **spam** or **ham**
(legitimate) using the SpamAssassin public corpus.

The project covers the full workflow required in the course:

**dataset → cleaning → EDA → preprocessing → feature extraction → supervised learning →
parameter tuning → unsupervised learning → evaluation → comparison → deployment → report.**

---

## 1. What is included

| File / folder | Purpose |
| --- | --- |
| `download_data.py` | Downloads `easy_ham_2` and `spam_2` from SpamAssassin and extracts them |
| `prepare_data.py` | Parses raw `.eml` files and builds `data/emails.csv` |
| `explore_data.py` | EDA: class balance, lengths, top words, figures |
| `train_models.py` | Trains/tunes/compares all models, evaluates, saves artifacts |
| `app.py` | Streamlit web application |
| `webapp/` | HTML/CSS/JS web app + small Flask API (`webapp/server.py`) |
| `predict.py` | Small command-line predictor |
| `requirements.txt` | Python dependencies |
| `REPORT_OUTLINE.md` | Academic report + presentation outline and defense questions |
| `data/` | Dataset (downloaded/generated, git-ignored) |
| `models/` | Saved pipeline + metrics (generated) |
| `reports/` | CSV results, figures, auto-generated summary (generated) |

---

## 2. Quick start (Linux / macOS)

```bash
cd MlProject
./run_pipeline.sh          # install + download + prepare + EDA + train, in order
streamlit run app.py       # launch the Streamlit demo
# or, for the HTML/CSS/JS app:
python webapp/server.py    # then open http://127.0.0.1:5000
```

Or run the steps manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python download_data.py     # downloads the two SpamAssassin subsets
python prepare_data.py      # creates data/emails.csv
python explore_data.py      # EDA figures
python train_models.py      # models + all CSVs and figures (a few minutes)
streamlit run app.py        # Streamlit web application
python webapp/server.py     # HTML/CSS/JS web application (port 5000)
```

On **Windows (PowerShell)** activate the environment with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If PowerShell blocks the activation script, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once for the session.

### Expected execution order

| # | Command | Produces |
| --- | --- | --- |
| 1 | `pip install -r requirements.txt` | dependencies |
| 2 | `python download_data.py` | `data/raw/easy_ham_2` and `data/raw/spam_2` files |
| 3 | `python prepare_data.py` | `data/emails.csv` |
| 4 | `python explore_data.py` | EDA figures |
| 5 | `python train_models.py` | model, metrics, experiments, figures |
| 6 | `streamlit run app.py` | web demo |
| 7 | `python webapp/server.py` | HTML/CSS/JS web app on port 5000 |

---

## 3. Dataset

**SpamAssassin Public Corpus** (public, widely used academic benchmark):

- `easy_ham_2` → legitimate emails → label `ham`
- `spam_2` → spam emails → label `spam`

### Direct download links

You do **not** need to commit the emails to the repository. Download them straight
from the public SpamAssassin archive, or simply run `python download_data.py`.

| File | Contents | Size | SHA-256 |
| --- | --- | --- | --- |
| [`20030228_easy_ham_2.tar.bz2`](https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham_2.tar.bz2) | legitimate emails (ham) | 1.1 MB | `b4bd3dc5ae5b40f38e99a0e41ad7d16b428b56e818e3a6ffa07330d62004dd38` |
| [`20030228_spam_2.tar.bz2`](https://spamassassin.apache.org/old/publiccorpus/20030228_spam_2.tar.bz2) | spam emails | 2.0 MB | `40bc444c596ff3e71505ae334f115b16f9b946786ee68f09b921b6b99217fd00` |
| [Public corpus index](https://spamassassin.apache.org/old/publiccorpus/) | all SpamAssassin subsets | — | — |

The downloaded archives go to `data/archives/`, are extracted into `data/raw/`, and
are ignored by Git. `data/emails.csv` (about 10 MB) is also generated locally rather
than committed, so the repository stays small and always reproducible from the
original source.

The two subsets are roughly balanced (about 1,400 emails each), which avoids the
"always predict the majority class" trap. `prepare_data.py`:

1. parses every email with Python's `email` library,
2. extracts the Subject header and the `text/plain` body (falls back to HTML → text),
3. decodes broken charsets safely,
4. builds `text = "subject: ..." + body`,
5. removes duplicate emails,
6. writes a CSV with columns `subject`, `body`, `text`, `label`.

The raw corpus contains `cmds` files and a few unreadable messages; these are skipped.

---

## 4. Method summary

### Preprocessing experiments

| ID | Features | Classifier |
| --- | --- | --- |
| E1 | CountVectorizer (bag of words, 20k) | Multinomial NB |
| E2 | TF-IDF (20k) | Multinomial NB |
| E3 | TF-IDF + English stopwords | Multinomial NB |
| E4 | TF-IDF + stopwords + unigrams & bigrams | Multinomial NB |
| E5 | TF-IDF + stopwords + Porter stemming | Multinomial NB |
| E6 | TF-IDF + stopwords (binarized) | Bernoulli NB |
| E7 | TF-IDF + stopwords | Logistic Regression |
| E3-tuned | E3 with the best `alpha` from the sweep | Multinomial NB |

### Hyperparameter experiment

`alpha` (Laplace smoothing) is tested at **0.1, 0.5, 1.0 and 2.0**. Smoothing avoids
zero probabilities for words unseen in a class during training.

### Unsupervised learning

K-Means is applied to TF-IDF vectors (labels are **not** used) for **K = 2, 3, 4**, and
K = 2…8 for the elbow curve. Clusters are evaluated afterwards with:

- **Inertia** (within-cluster distance),
- **Silhouette score** (cluster separation),
- **Adjusted Rand Index** and **Normalized Mutual Information** (agreement with true labels),
- **Purity** (majority-class share of each cluster).

### Evaluation protocol (important for the defense)

- Stratified **80/20** train/test split (`random_state=42`).
- **All model selection uses 5-fold stratified cross-validation on the training split only.**
- The selected model is then refit on the full training split and evaluated **once** on the
  untouched test split.
- Metrics: accuracy, precision, recall, F1 (positive class = spam), ROC-AUC, confusion matrix.

Why precision/recall/F1 and not accuracy alone? With imbalanced costs, a false positive
(a legitimate email marked as spam) can make someone miss an important message, while a
false negative lets spam through. Both errors are visible in the confusion matrix.

---

## 5. Results

Measured on **2,716 emails** (1,389 ham / 1,327 spam), stratified 80/20 split,
`random_state=42`. Selection uses 5-fold CV on the training split; the test column is
the final hold-out evaluation.

### Supervised comparison (sorted by CV F1)

| Experiment | CV F1 | Test acc. | Test prec. | Test rec. | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **E2 TF-IDF + MultinomialNB** | **0.9873 ± 0.0072** | **0.9835** | **0.9923** | **0.9737** | **0.9829** |
| E3-tuned TF-IDF + stopwords + MNB (α=0.1) | 0.9868 ± 0.0065 | 0.9798 | 0.9885 | 0.9699 | 0.9791 |
| E1 CountVectorizer + MultinomialNB | 0.9839 ± 0.0066 | 0.9798 | 0.9923 | 0.9662 | 0.9790 |
| E5 TF-IDF + stemming + MultinomialNB | 0.9835 ± 0.0045 | 0.9761 | 0.9810 | 0.9699 | 0.9754 |
| E7 TF-IDF + Logistic Regression | 0.9831 ± 0.0074 | 0.9853 | 0.9886 | 0.9812 | 0.9849 |
| E3 TF-IDF + stopwords + MultinomialNB | 0.9831 ± 0.0072 | 0.9798 | 0.9848 | 0.9737 | 0.9792 |
| E4 TF-IDF + unigrams & bigrams + MNB | 0.9824 ± 0.0077 | 0.9853 | 0.9924 | 0.9774 | 0.9848 |
| E6 TF-IDF + BernoulliNB | 0.9607 ± 0.0112 | 0.9485 | 0.9722 | 0.9211 | 0.9459 |

**Selected and deployed model:** E2 TF-IDF + MultinomialNB

- CV F1 = **0.9873 ± 0.0072**, test accuracy = **0.9835**, test F1 = **0.9829**,
  ROC-AUC = **0.9975**
- Confusion matrix on the 544 test emails: **TN = 276, FP = 2, FN = 7, TP = 259**
  (only 2 legitimate emails wrongly flagged as spam)
- Logistic Regression and the bigram model are marginally better on the single test
  split (F1 0.9849 / 0.9848), but E2 wins the CV-based selection — a useful discussion
  point on model-selection variance.

### Alpha sweep (TF-IDF + stopwords + MultinomialNB)

| Alpha | CV F1 | Test F1 |
| ---: | ---: | ---: |
| 0.1 | 0.9868 | 0.9791 |
| 0.5 | 0.9845 | 0.9773 |
| 1.0 | 0.9831 | 0.9792 |
| 2.0 | 0.9817 | 0.9754 |

Less smoothing (α = 0.1) helps slightly, but the stopword-free E2 model remains the
best Naive Bayes variant overall.

### K-Means (unsupervised, labels not used)

| K | Inertia | Silhouette | ARI | NMI | Purity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2583.47 | 0.0159 | 0.0894 | 0.1893 | 0.6499 |
| 3 | 2539.65 | 0.0202 | 0.1153 | 0.1756 | 0.6867 |
| 4 | 2509.98 | 0.0226 | 0.1600 | 0.2148 | 0.7364 |

The clusters partially overlap with the true classes (purity rises with K) but the low
ARI/NMI show that lexical clusters do **not** naturally reproduce the spam/ham labels —
a good argument for using supervised learning.

> Reproduce these numbers with `python train_models.py`. The summary is also written to
> `reports/results_summary.md`.

Full machine-readable results: `reports/supervised_results.csv`,
`reports/alpha_sweep.csv`, `reports/kmeans_results.csv`, and the auto-generated
`reports/results_summary.md`.

Figures produced:

| Figure | Content |
| --- | --- |
| `reports/class_distribution.png` | Ham vs spam counts |
| `reports/email_length_by_class.png` | Email length distributions |
| `reports/top_words_by_class.png` | Most frequent words per class |
| `reports/model_comparison.png` | CV F1 vs test F1 for every experiment |
| `reports/alpha_sweep.png` | Effect of `alpha` |
| `reports/confusion_matrix.png` | Errors of the selected model |
| `reports/top_features.png` | Most informative spam/ham words |
| `reports/kmeans_elbow.png` | Inertia and silhouette vs K |
| `reports/kmeans_clusters.png` | Clusters vs true labels (2-D SVD) |

---

## 6. Deployment

### Streamlit app

```bash
streamlit run app.py
```

The app has three tabs:

1. **Classify an email** — paste text, get the prediction, spam probability, and the tokens
   that pushed the decision.
2. **Experiments & results** — comparison table, confusion matrix, alpha curve, K-Means plots.
3. **How it works** — pipeline and Bayes' theorem explanation (useful for the demo).

Two example buttons (spam / ham) make the live demonstration fast.

### HTML / CSS / JavaScript app

For a plain browser UI (no Streamlit), run the small Flask server that exposes the
trained model as a JSON API:

```bash
python webapp/server.py                 # http://127.0.0.1:5000
python webapp/server.py --port 5055     # optional custom port
```

Then open <http://127.0.0.1:5000>. The frontend is pure HTML/CSS/JS
(`webapp/static/`); the browser sends the email to the Flask API, which loads
`models/spam_classifier.joblib` and returns the label, both probabilities, and the
top spam/ham tokens. A browser cannot load a `.joblib` file directly, which is why
the tiny backend is needed. Keyboard shortcut: `Ctrl`/`Cmd` + `Enter`.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Serves the app |
| `/api/health` | GET | Checks that the API and model are ready |
| `/api/model` | GET | Model metadata for the "Model in use" card |
| `/api/predict` | POST | JSON `{ "subject": "...", "body": "..." }` → prediction |

### Command line

```bash
python predict.py "Congratulations! You won a free prize, click here"
python predict.py --file email.txt
cat email.txt | python predict.py
```

---

## 7. Mapping to the 9 required elements

| # | Requirement | Where it is covered |
| --- | --- | --- |
| 1 | Problem definition & dataset | `README.md` §3, report §1–3 |
| 2 | Data exploration (EDA) | `explore_data.py`, `reports/eda_summary.txt`, figures |
| 3 | Data cleaning & preprocessing | `prepare_data.py`, vectorizer pipeline (lowercasing, stopwords, stemming) |
| 4 | Feature extraction comparison | E1 vs E2 vs E3 vs E4 vs E5 |
| 5 | Supervised learning | Multinomial NB, Bernoulli NB, Logistic Regression |
| 6 | Algorithm parameterization | `alpha` sweep (0.1–2.0), CV-based tuning |
| 7 | Unsupervised learning | K-Means with K = 2, 3, 4 + internal/external metrics |
| 8 | Evaluation & comparison | accuracy, precision, recall, F1, ROC-AUC, confusion matrix, CV vs test |
| 9 | Deployment & communication | Streamlit app, HTML/CSS/JS web app, report outline, 9-slide presentation plan |

> If your syllabus numbers the requirements differently, keep the same artifacts and rename
> the rows — every element is implemented and documented.

---

## 8. Reproducibility

- Every random operation uses `random_state=42`.
- The split is stratified, so both classes keep their proportions.
- The vectorizer lives **inside** the scikit-learn `Pipeline`, so it is fitted only on
  training data (no data leakage).
- `models/spam_classifier.joblib` contains both the fitted vectorizer and the classifier.
- Re-running `train_models.py` overwrites results deterministically (apart from small
  timing differences).

---

## 9. Troubleshooting

| Problem | Fix |
| --- | --- |
| `data/emails.csv not found` | Run `python prepare_data.py` (after `download_data.py`) |
| `Model not found` in the app | Run `python train_models.py` |
| Download error | Check the internet connection; the corpus URL is `spamassassin.apache.org/old/publiccorpus/` |
| `streamlit: command not found` | Activate the virtual environment first |
| Plots do not appear | Make sure `reports/` exists and `train_models.py` finished without errors |
| Slow first run | NLTK's Porter stemmer and scikit-learn need a few seconds to warm up |

---

## 10. Team division (3 students)

| Student | Main responsibility |
| --- | --- |
| Student 1 | Dataset, cleaning, EDA, preprocessing, feature extraction (E1–E5) |
| Student 2 | Naive Bayes variants, alpha tuning, Logistic Regression, K-Means, evaluation |
| Student 3 | Streamlit app, figures, report organization, presentation |

All three must be able to explain the pipeline, the evaluation protocol, and the results.

---

## 11. Limitations & academic honesty

- SpamAssassin is an academic corpus from 2002–2003; real spam today looks different.
- A deployed filter would need continuous retraining, sender reputation, header analysis,
  URL reputation and user feedback.
- The project is for coursework and demonstration, not production security.
- Report your **own** measured numbers (they are generated by the scripts); do not invent
  results. Cite the SpamAssassin corpus and scikit-learn.
