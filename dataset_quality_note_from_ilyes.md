# Dataset Quality & Out-of-Domain Behavior Note — From Ilyes (Member 2)

## Summary

When testing everyday legitimate (non-spam) emails on both the **unsupervised clustering model** and the **supervised Naive Bayes model**, several realistic non-spam messages are flagged as `spam`.

This note documents **why** this happens on the current `easy_ham_2 + spam_2` dataset, shows measured diagnostic examples, and explains why **improving dataset diversity** matters much more than changing the clustering algorithm—while also serving as a valuable discussion point for our report and defense.

---

## 1. Root Cause: Mailing-List Domain Bias in `easy_ham_2`

In `download_data.py`, the project uses two subsets of the 2002–2003 SpamAssassin public corpus (`2,716` unique emails after `prepare_data.py`: `1,389` ham, `1,327` spam).

Inspecting the discovered clusters in `unsupervised/results/cluster_profiles.csv` reveals what `ham` actually looks like in this corpus:

| Cluster | Size (Train) | Majority Label | Purity | Top TF-IDF Terms |
| --- | ---: | --- | ---: | --- |
| Cluster 0 | 789 | `ham` | 0.8885 | `net, com, lists, http, listinfo, sourceforge, razor, rpm, list, spamassassin, sf, fork` |
| Cluster 1 | 392 | `ham` | 0.9796 | `linux, ilug, irish, maintainer, listmaster, subscription, group, users, www, information, mailman, list` |
| Cluster 2 | 991 | `spam` | 0.9738 | `click, free, email, com, removed, credit, remove, home, receive, business, http, money` |

Almost all `ham` emails in `easy_ham_2` come from **2002–2003 open-source / Linux / SourceForge / ILUG developer mailing lists**. Everyday non-technical emails (order receipts, job alerts, personal messages, modern newsletters) are practically absent from the `ham` split, whereas `spam_2` contains commercial and personal-style vocabulary (`click`, `free`, `email`, `home`, `business`, `remove`).

As a result, **any model trained only on `easy_ham_2` vs `spam_2` implicitly learns `"not a Linux/SourceForge developer email" ≈ spam`**.

---

## 2. Measured Evidence on Realistic Non-Spam Examples

Testing 4 everyday non-spam emails directly against both saved pipelines (`unsupervised/models/best_unsupervised_pipeline.joblib` and `models/spam_classifier.joblib`) shows that **both** approaches fail on out-of-domain ham:

| Sample Email | K-Means (`k=3`, `tfidf_svd_50_l2`) | K-Means (`k=8`, `tfidf_svd_50_l2`) | Supervised (`E2 MultinomialNB`) |
| --- | --- | --- | --- |
| **Meeting tomorrow**<br>*"Hi Sarah, can we move our project meeting to 2pm tomorrow? Thanks, Ali."* | `ham` (Cluster 0) | `ham` (Cluster 4) | `spam` (`0.5789`) |
| **Invoice / order confirmation**<br>*"Hello, your order #4812 has been shipped. Click here to view your receipt and contact our support email if you have any questions."* | `spam` (Cluster 2) | `spam` (Cluster 2) | `spam` (`0.9567`) |
| **Newsletter / job alert**<br>*"Hi, check out our free weekly newsletter for software engineering jobs and business updates. Click here to unsubscribe or remove your email."* | `spam` (Cluster 2) | `spam` (Cluster 2) | `spam` (`0.9424`) |
| **Short casual**<br>*"Hey, I am at home now, call me when you are free!"* | `spam` (Cluster 2) | `spam` (Cluster 5) | `spam` (`0.7387`) |

---

## 3. Dataset Improvement vs. Changing the Unsupervised Algorithm

### Why switching clustering algorithms alone is not enough
Across 117 unsupervised experiments (`unsupervised/results/unsupervised_results.csv`), `K-Means (k=3)` on `tfidf_svd_50_l2` already achieved the strongest full-coverage result (`Test Acc = 0.9320`, `Test F1 = 0.9279`, `ARI = 0.5923`, `Purity = 0.9438`), ahead of:
- `Agglomerative (complete, k=5)` on `raw_tfidf`: `Test Acc = 0.9118`, `Test F1 = 0.9059`
- `Agglomerative (ward, k=4)` on `tfidf_svd_50_l2`: `Test Acc = 0.8805`, `Test F1 = 0.8794`
- `DBSCAN (eps=0.5, min_samples=10)` on `tfidf_svd_50_l2`: `Test Acc = 0.8676`, `Test F1 = 0.8767` (with `46.5%` of training emails labeled as `-1` noise)
- `Gaussian Mixture (k=4, cov=diag)` on `raw_tfidf`: `Test Acc = 0.8621`, `Test F1 = 0.8380`

Because **personal/transactional ham vocabulary does not exist in `easy_ham_2`**, neither a different clustering algorithm nor a higher cluster count ($k=8$) can create a dedicated "personal/receipts ham" cluster out of missing training examples.

### Concrete ways to improve real-world behavior

1. **Expand the dataset with diverse non-mailing-list ham (highest impact):**
   - Include SpamAssassin's `hard_ham` subset (legitimate commercial newsletters, HTML confirmations, and business mail that intentionally resemble spam surface features) and `easy_ham`, or combine with a corporate/personal email corpus such as Enron-Spam.
   - *Team note:* If we expand `data/emails.csv`, both `train_models.py` (supervised) and `unsupervised/train_clustering.py` (unsupervised) should be re-run on the updated dataset so the comparison stays apples-to-apples.
2. **Pair richer data with higher $K$ and bigrams (`ngram_range=(1, 2)`):**
   - With `easy_ham_2` alone, $k=3$ was ideal (`2` mailing-list ham clusters + `1` spam cluster). With diverse ham genres (work, receipts, newsletters, developer lists), ham splits into more natural sub-topics, so $K$ should increase (e.g., $k=6..15$) and TF-IDF should include bigrams (`ngram_range=(1, 2)`) and stricter `max_df` filtering to distinguish `"are you free"` / `"view your receipt"` from `"free prize"` / `"click here"`.
3. **Add a conservative false-positive guard in `unsupervised/predict.py`:**
   - Require both minimum centroid proximity (rejecting out-of-domain emails that lie far from all centroids) and a clear affinity margin before predicting `spam`, defaulting uncertain emails to `ham` since false positives (blocking legitimate mail) are costlier than false negatives.
4. **Keep Supervised Naive Bayes / Logistic Regression for primary production filtering:**
   - Even on the same split, supervised learning optimizes the spam/ham boundary (`Test F1 = 0.9829` for `E2 MultinomialNB` vs `0.9279` for `K-Means k=3`), whereas clustering groups by overall topical similarity.

---

## 4. How to Use This in the Report & Presentation

- **Keep the current `easy_ham_2 + spam_2` numbers as our official benchmark** so all supervised and unsupervised models are compared fairly on the exact same 544 hold-out emails.
- **Present this analysis in the Discussion / Limitations / Error Analysis section**: showing that even a 98.3% F1 model fails on modern personal/transactional ham due to 2002–2003 mailing-list domain shift demonstrates strong data-centric ML critical thinking for the defense.
