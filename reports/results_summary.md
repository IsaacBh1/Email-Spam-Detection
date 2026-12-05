# Experimental results (auto-generated)

Generated on **2026-12-05T02:32:20** by `train_models.py`.

## Dataset and protocol

- Dataset: **2716 emails** (ham = 1389, spam = 1327)
- Split: stratified **80/20** train/test (`random_state=42`)
- Training emails: **2172** / Test emails: **544**
- Model selection: **5-fold stratified cross-validation on the training split only**
- Final evaluation: one pass on the untouched hold-out test split

## Supervised learning (sorted by CV F1)

| experiment                                              | algorithm           |   cv_f1_mean |   cv_f1_std |   test_accuracy |   test_precision |   test_recall |   test_f1 |
|:--------------------------------------------------------|:--------------------|-------------:|------------:|----------------:|-----------------:|--------------:|----------:|
| E2 TF-IDF + MultinomialNB                               | Multinomial NB      |       0.9873 |      0.0072 |          0.9835 |           0.9923 |        0.9737 |    0.9829 |
| E3-tuned TF-IDF + stopwords + MultinomialNB (alpha=0.1) | Multinomial NB      |       0.9868 |      0.0065 |          0.9798 |           0.9885 |        0.9699 |    0.9791 |
| E1 CountVectorizer + MultinomialNB                      | Multinomial NB      |       0.9839 |      0.0066 |          0.9798 |           0.9923 |        0.9662 |    0.979  |
| E5 TF-IDF + stemming + MultinomialNB                    | Multinomial NB      |       0.9835 |      0.0045 |          0.9761 |           0.981  |        0.9699 |    0.9754 |
| E7 TF-IDF + LogisticRegression                          | Logistic Regression |       0.9831 |      0.0074 |          0.9853 |           0.9886 |        0.9812 |    0.9849 |
| E3 TF-IDF + stopwords + MultinomialNB                   | Multinomial NB      |       0.9831 |      0.0072 |          0.9798 |           0.9848 |        0.9737 |    0.9792 |
| E4 TF-IDF + unigrams+bigrams + MultinomialNB            | Multinomial NB      |       0.9824 |      0.0077 |          0.9853 |           0.9924 |        0.9774 |    0.9848 |
| E6 TF-IDF + BernoulliNB                                 | Bernoulli NB        |       0.9607 |      0.0112 |          0.9485 |           0.9722 |        0.9211 |    0.9459 |

> `cv_*` = mean cross-validation score on the training split; `test_*` = hold-out test score.
> The model is selected by **CV F1**, not by the test score.

## MultinomialNB alpha sweep

|   alpha |   cv_f1_mean |   cv_f1_std |   test_accuracy |   test_f1 |
|--------:|-------------:|------------:|----------------:|----------:|
|     0.1 |       0.9868 |      0.0065 |          0.9798 |    0.9791 |
|     0.5 |       0.9845 |      0.0061 |          0.9779 |    0.9773 |
|     1   |       0.9831 |      0.0072 |          0.9798 |    0.9792 |
|     2   |       0.9817 |      0.01   |          0.9761 |    0.9754 |

## Unsupervised learning - K-Means

|   k |   inertia |   silhouette |   adjusted_rand_index |   normalized_mutual_info |   purity |
|----:|----------:|-------------:|----------------------:|-------------------------:|---------:|
|   2 |   2583.47 |       0.0159 |                0.0894 |                   0.1893 |   0.6499 |
|   3 |   2539.65 |       0.0202 |                0.1153 |                   0.1756 |   0.6867 |
|   4 |   2509.98 |       0.0226 |                0.16   |                   0.2148 |   0.7364 |

K-Means never sees the labels while clustering. ARI, NMI and purity are computed
afterwards only to compare the discovered clusters with the true spam/ham labels.
Cluster IDs are arbitrary, so purity is the easiest metric to interpret.

## Selected model

- **E2 TF-IDF + MultinomialNB**
- CV F1 = **0.9873 +/- 0.0072**
- Test F1 = **0.9829**, accuracy = **0.9835**
- Confusion matrix: TN=276, FP=2, FN=7, TP=259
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
