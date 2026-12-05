# Academic Report & Presentation Outline

**Project:** Email Spam Detection Using Naive Bayes
**Dataset:** SpamAssassin Public Corpus (`easy_ham_2`, `spam_2`)
**Course:** Data Mining / Machine Learning
**Group members:** _[Student 1]_, _[Student 2]_, _[Student 3]_

This document gives the report structure, which figures/tables to use, a 9-slide
presentation plan, a live-demo script, and likely defense questions with answers.
All numbers should be copied from `reports/results_summary.md` **after** running
`python train_models.py`.

---

## Part A — Written report (13 sections)

### Title page
- Project title, course, professor, group members, date.
- One-sentence description: "A supervised and unsupervised study of email spam
  classification on the SpamAssassin corpus, deployed as a Streamlit application."

### Abstract (150–200 words)
Summarize: problem, dataset size, preprocessing, algorithms compared, best result
(accuracy/F1), K-Means findings, and the deployed application. Write it **last**.

---

### 1. Introduction
- Email volume and the cost of spam (time loss, phishing, malware).
- Why automatic filtering is a text-classification problem.
- Goal: build and evaluate a spam/ham classifier, compare algorithms, deploy a demo.
- Contributions: reproducible pipeline, preprocessing comparison, tuned Naive Bayes,
  unsupervised analysis, web application.

### 2. Problem definition and objectives
- Formal task: given an email text \(x\), predict \(y \in \{\text{spam}, \text{ham}\}\).
- Binary text classification with two error types:
  - false positive = legitimate email marked spam (costly: missed important email),
  - false negative = spam allowed through.
- Objectives:
  1. Build a clean, reproducible dataset.
  2. Compare feature representations (Count vs TF-IDF, stopwords, n-grams, stemming).
  3. Tune Multinomial Naive Bayes (`alpha`).
  4. Compare with Bernoulli NB and Logistic Regression.
  5. Apply K-Means without labels and measure cluster quality.
  6. Deploy the best model with Streamlit.

### 3. Dataset description
- Source and license: SpamAssassin Public Corpus (Apache).
- Subsets: `easy_ham_2` (ham) and `spam_2` (spam).
- Number of raw files, kept emails, duplicates removed, final class distribution
  (from `python prepare_data.py` output).
- Example of a raw email structure (headers + body).
- Why this corpus: public, labelled, balanced, widely cited.

### 4. Data exploration (EDA)
Use the printed output and these figures:
- `reports/class_distribution.png` — class balance (≈50/50).
- `reports/email_length_by_class.png` — spam tends to have different length behaviour.
- `reports/top_words_by_class.png` — spam vocabulary ("free", "click", "money", "prize")
  vs ham vocabulary.
- Table: mean/median/min/max word counts per class, missing values, duplicates.

Discuss: balanced classes make accuracy meaningful, but precision/recall still matter
because the two errors have different costs.

### 5. Data preprocessing
- Parsing MIME emails (`email` library), extracting `text/plain`, HTML fallback.
- Subject + body concatenation; charset error handling.
- Deduplication.
- Text normalization: lowercasing, tokenization, stopword removal, optional Porter stemming.
- Explain that preprocessing is part of the **pipeline**, fitted on training data only.

### 6. Feature extraction
- Bag of Words (CountVectorizer): counts, vocabulary matrix example.
- TF-IDF: formula and intuition — rare/discriminative words get more weight.
- `max_features=20,000` (30,000 for bigrams) to control dimensionality.
- Unigrams vs bigrams ("free money" vs "free" + "money").
- Why the vectorizer must be inside the pipeline (no leakage).

Include a small 3-email toy matrix as a teaching example.

### 7. Supervised learning algorithms
- **Multinomial Naive Bayes**: Bayes' theorem, conditional independence assumption,
  multinomial likelihood, Laplace smoothing `alpha`.
- **Bernoulli Naive Bayes**: binary presence/absence features.
- **Logistic Regression**: discriminative baseline, sigmoid, regularization.
- Include the pipeline diagram: text → TF-IDF → classifier → label.

### 8. Unsupervised learning algorithm
- K-Means objective (minimize within-cluster squared distance).
- How TF-IDF vectors and Euclidean distance are used.
- Choice of K: elbow + silhouette for K = 2…8, detailed metrics for K = 2, 3, 4.
- External validation: ARI, NMI, purity (labels used only **after** clustering).
- Limitation: cluster IDs are arbitrary; clusters may not align with spam/ham.

### 9. Experimental results
Tables (auto-generated):

1. **Supervised comparison** — `reports/supervised_results.csv`
   Columns: experiment, algorithm, features, CV F1 ± std, test accuracy/precision/recall/F1/ROC-AUC.
2. **Alpha sweep** — `reports/alpha_sweep.csv`
   Rows: alpha = 0.1, 0.5, 1.0, 2.0 with CV and test F1.
3. **K-Means** — `reports/kmeans_results.csv`
   Rows: K = 2, 3, 4 with inertia, silhouette, ARI, NMI, purity.

Figures: `model_comparison.png`, `alpha_sweep.png`, `confusion_matrix.png`,
`top_features.png`, `kmeans_elbow.png`, `kmeans_clusters.png`.

Report exact values, not "approximately 99%".

### 10. Evaluation and comparison
- Explain the protocol: stratified 80/20 split, 5-fold CV on training, one final test pass.
- Why CV is used for selection (less optimistic than picking the best test score).
- Confusion matrix analysis: count false positives vs false negatives for the best model.
- Compare Count vs TF-IDF; with/without stopwords; unigrams vs bigrams; stemming.
- Compare NB with Logistic Regression and discuss the trade-off (speed, interpretability,
  probability calibration).
- K-Means: do unsupervised clusters recover spam/ham? Interpret ARI/NMI/purity.
- Error analysis: show 2–3 misclassified examples and explain why
  (short emails, mixed content, unusual vocabulary).

### 11. Application deployment
- Architecture: saved `joblib` pipeline (vectorizer + classifier) loaded by Streamlit.
- Screenshots of the three tabs.
- Live prediction, spam probability, and token-level explanation.
- How to run: `streamlit run app.py`.
- Limitations of the demo.

### 12. Discussion
- What worked and why (TF-IDF + NB is strong on bag-of-words spam).
- Smoothing effect: too little → overfitting/zero probabilities; too much → underfitting.
- Bigrams/stemming: do they actually help on this corpus? Use measured numbers.
- Unsupervised vs supervised: why labels still matter.
- Threats to validity: dataset age, duplicates, domain shift, class balance not realistic.

### 13. Conclusion and future work
- Summarize the best model and its measured performance.
- Answer the objectives one by one.
- Future work: cross-corpus validation, calibration, deep learning/transformers,
  header/metadata features, real-time deployment, user feedback loop.

### References
- SpamAssassin Public Corpus.
- scikit-learn documentation (Pedregosa et al., 2011).
- Manning, Raghavan & Schütze, *Introduction to Information Retrieval* (NB, TF-IDF).
- Any additional course material used.

### Appendices
- Full experiment table, additional plots, code structure, individual contributions.

---

## Part B — 9-slide presentation (10–12 minutes)

| Slide | Content | Time |
| --- | --- | --- |
| 1 | Title, team, one-sentence goal | 45 s |
| 2 | Problem & objectives; spam vs ham; cost of false positives | 1 min |
| 3 | Dataset: source, size, class balance (class distribution figure) | 1 min |
| 4 | Preprocessing & features: email parsing → TF-IDF, pipeline diagram | 1.5 min |
| 5 | Algorithms: Multinomial NB formula, Bernoulli NB, Logistic Regression, K-Means | 1.5 min |
| 6 | Experimental setup: split, 5-fold CV, alpha sweep, metrics | 1.5 min |
| 7 | Results: comparison table + confusion matrix + K-Means table | 1.5 min |
| 8 | Live demo: Streamlit app (spam example → ham example) | 2 min |
| 9 | Conclusion, limitations, future work, Q&A | 45 s |

**Design advice:** one message per slide, large fonts, no paragraphs. Put the detailed
tables in the appendix/backup slides. Every team member presents at least one slide.

### Live demo script (2 minutes)

1. Open the app (`streamlit run app.py`).
2. Click **Load spam example** → **Analyze email** → point out the red verdict, high spam
   probability, and the tokens "free", "click", "prize".
3. Click **Load ham example** (the Linux kernel-patch email) → **Analyze email** → green
   verdict, low spam probability.
4. Switch to **Experiments & results** → show the comparison table and confusion matrix.
5. Mention the model is a saved pipeline, so the vectorizer and classifier always match.

**Backup plan:** if the live app fails, show screenshots and run
`python predict.py "..."` in the terminal.

---

## Part C — Likely defense questions

1. **Why Naive Bayes?**
   Fast, interpretable, works well with high-dimensional sparse text, strong baseline,
   handles many features with little training data.

2. **Why is it "naive"?**
   It assumes words are conditionally independent given the class, which is false in
   natural language, yet the classifier still performs well in practice.

3. **What does alpha do?**
   Laplace/additive smoothing. It prevents zero probabilities for unseen words and
   controls over/underfitting. We selected it by cross-validation.

4. **Why TF-IDF instead of raw counts?**
   TF-IDF down-weights words that appear in almost every email and up-weights
   discriminative words. We measured both (E1 vs E2).

5. **Why remove stopwords?**
   They are frequent and mostly non-informative; removing them reduces dimensionality.
   We measured the effect (E2 vs E3).

6. **Why put the vectorizer in a pipeline?**
   To fit it only on training data and avoid data leakage; at prediction time the same
   vocabulary and IDF weights are applied.

7. **Why not report only accuracy?**
   Accuracy hides the error types. Precision/recall/F1 and the confusion matrix show
   false positives and false negatives, which have different costs in spam filtering.

8. **What is the difference between CV and test results?**
   CV on the training split is used to choose/tune the model; the test split is used once
   for the final unbiased estimate.

9. **Why is K-Means unsupervised, and how did you evaluate it?**
   It never sees labels. We evaluate the discovered clusters afterwards with ARI, NMI,
   purity, silhouette and inertia.

10. **Why does K-Means not perfectly recover spam/ham?**
    Clusters group by overall lexical similarity, not by the spam/ham concept; spam is
    diverse, and cluster IDs are arbitrary.

11. **What is a false positive here, and why is it dangerous?**
    A legitimate email classified as spam; the user may miss important mail. That is why
    precision matters.

12. **What are the limitations of the dataset?**
    It is old (2002–2003), balanced, and not representative of modern spam/phishing.
    Performance would drop on recent data without retraining.

13. **How would you improve the model?**
    More recent data, cross-corpus testing, header/URL features, calibration, ensemble
    or transformer models, continuous retraining.

14. **Why is Bernoulli NB different?**
    It models word presence/absence (binary) instead of counts; it can be better when
    short documents and presence matters more than frequency.

15. **Why Logistic Regression as a comparison?**
    It is a strong discriminative linear baseline; comparing generative (NB) and
    discriminative models shows the trade-off.

16. **What does the saved `.joblib` contain?**
    The fitted TF-IDF vectorizer and the fitted classifier, so preprocessing and
    prediction are identical to training.

17. **How do you know there is no data leakage?**
    The split happens before fitting; the vectorizer is inside the pipeline; all tuning
    uses CV on the training split only.

18. **What happens with an empty or very short email?**
    The vectorizer produces an empty/very sparse vector; the prediction falls back to the
    class prior. The app warns on empty input.

19. **Why is the dataset split stratified?**
    To preserve the ham/spam proportion in both splits and make the evaluation stable.

20. **Which model would you deploy and why?**
    The best Naive Bayes variant by CV F1 (see `models/best_model_info.txt`): it is fast,
    interpretable, and its measured performance is competitive with Logistic Regression.

---

## Part D — Submission checklist

- [ ] `python download_data.py` runs from a clean checkout.
- [ ] `python prepare_data.py` prints the class distribution and writes `data/emails.csv`.
- [ ] `python explore_data.py` writes all EDA figures.
- [ ] `python train_models.py` completes and writes every artifact.
- [ ] `streamlit run app.py` works and classifies both examples correctly.
- [ ] `reports/supervised_results.csv`, `alpha_sweep.csv`, `kmeans_results.csv` exist.
- [ ] `models/spam_classifier.joblib` and `models/metrics.json` exist.
- [ ] Report uses the **actual** numbers from `reports/results_summary.md`.
- [ ] Every group member can explain the pipeline and their part.
- [ ] Presentation fits in 10–12 minutes (rehearse with a timer).
- [ ] Backup screenshots of the app and results are ready.
- [ ] References and individual contributions are included.

---

## Part E — One-paragraph project summary (for the report abstract)

> This project studies automatic email spam detection on the SpamAssassin public corpus.
> Raw MIME emails are parsed into a labelled text dataset, explored, and transformed with
> bag-of-words and TF-IDF representations. Several Naive Bayes variants are trained and
> tuned with cross-validation, and compared with Logistic Regression. An unsupervised
> K-Means analysis examines whether the text naturally separates into spam-like and
> ham-like groups. The best Naive Bayes pipeline is deployed as an interactive Streamlit
> application that classifies new emails and explains its decision with the most
> influential tokens. All experiments are reproducible with a fixed random seed and a
> leakage-free pipeline.
