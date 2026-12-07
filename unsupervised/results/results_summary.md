# Unsupervised Learning Experimental Results (Auto-Generated)

Generated on **2026-12-05T03:27:36** by `unsupervised/train_clustering.py`.

## Protocol

- Dataset: **2716 emails** (ham = 1389, spam = 1327)
- Shared base cleaning: `prepare_data.py` (header/HTML stripping, deduplication) + `base_clean_text` (lowercasing, `ENGLISH_STOP_WORDS` removal)
- Split: **stratified 80/20** (`random_state=42`, train = **2172**, test = **544** — identical to `train_models.py`)
- Labels withheld during preprocessing and clustering; used only post-hoc for ARI/NMI/Purity and training-cluster majority mapping.

## Top 15 Unsupervised Runs (sorted by ARI)

```
          method            parameters   preprocessing  silhouette  davies_bouldin    ari    nmi  purity  test_accuracy  test_f1
         K-Means        k=3, n_init=10 tfidf_svd_50_l2      0.1137          3.0148 0.5923 0.5701  0.9438         0.9320   0.9279
         K-Means        k=4, n_init=10 tfidf_svd_50_l2      0.1332          2.5467 0.4594 0.4377  0.9194         0.9118   0.9073
         K-Means        k=5, n_init=10 tfidf_svd_50_l2      0.1577          2.2654 0.4560 0.4348  0.9194         0.9136   0.9084
   Agglomerative linkage=complete, k=5       raw_tfidf      0.0068          7.0383 0.4044 0.3482  0.8485         0.9118   0.9059
   Agglomerative     linkage=ward, k=4 tfidf_svd_50_l2      0.1305          2.4502 0.3759 0.3639  0.8785         0.8805   0.8794
   Agglomerative     linkage=ward, k=5 tfidf_svd_50_l2      0.1518          2.1406 0.3671 0.3599  0.8785         0.8787   0.8778
Gaussian Mixture         k=4, cov=diag       raw_tfidf      0.0229          7.7158 0.3556 0.3816  0.8642         0.8621   0.8380
         K-Means        k=7, n_init=10    tfidf_svd_50      0.0973          2.1272 0.3313 0.3782  0.8651         0.8493   0.8194
Gaussian Mixture         k=5, cov=diag       raw_tfidf      0.0241          7.3807 0.3204 0.3840  0.8955         0.8879   0.8742
Gaussian Mixture         k=6, cov=diag       raw_tfidf      0.0285          6.6281 0.3197 0.3751  0.8973         0.8915   0.8793
   Agglomerative     linkage=ward, k=6 tfidf_svd_50_l2      0.1566          2.0957 0.3195 0.3436  0.8785         0.8805   0.8799
         K-Means        k=8, n_init=10       raw_tfidf      0.0326          5.5790 0.3027 0.3668  0.8881         0.8860   0.8755
Gaussian Mixture         k=4, cov=diag tfidf_svd_50_l2      0.1007          3.7568 0.2992 0.3254  0.8596         0.8695   0.8588
         K-Means        k=7, n_init=10       raw_tfidf      0.0310          5.9376 0.2826 0.3751  0.8918         0.8805   0.8682
   Agglomerative linkage=complete, k=6       raw_tfidf      0.0099          7.3103 0.2781 0.2781  0.8485         0.9081   0.9012
```

## K-Means Sweep on `tfidf_svd_50_l2` (k = 2..10)

```
     parameters   inertia  silhouette  davies_bouldin    ari    nmi  purity  test_accuracy  test_f1
 k=2, n_init=10 1594.5126      0.0921          2.0888 0.1034 0.2044  0.6611         0.6526   0.7357
 k=3, n_init=10 1489.8130      0.1137          3.0148 0.5923 0.5701  0.9438         0.9320   0.9279
 k=4, n_init=10 1393.4089      0.1332          2.5467 0.4594 0.4377  0.9194         0.9118   0.9073
 k=5, n_init=10 1325.4656      0.1577          2.2654 0.4560 0.4348  0.9194         0.9136   0.9084
 k=6, n_init=10 1279.7393      0.1584          2.7993 0.2723 0.3552  0.9116         0.8971   0.8935
 k=7, n_init=10 1237.3107      0.1613          2.6192 0.2469 0.3395  0.9084         0.8971   0.8947
 k=8, n_init=10 1209.3630      0.1697          2.7416 0.2186 0.3373  0.8983         0.9081   0.8975
 k=9, n_init=10 1175.9385      0.1707          2.6559 0.1974 0.3233  0.8923         0.8915   0.8850
k=10, n_init=10 1144.3162      0.1624          2.3619 0.2222 0.3382  0.9213         0.9136   0.9171
```

## SVD Dimensionality Ablation (`K-Means k=3, L2-normalized`)

```
 n_components  explained_variance   inertia  silhouette  davies_bouldin    ari    nmi  purity  test_accuracy  test_f1
           10              0.0833  814.6830      0.3181          1.5521 0.5830 0.5610  0.9411         0.9283   0.9237
           20              0.1256 1091.1152      0.2237          2.0502 0.5813 0.5597  0.9406         0.9246   0.9194
           50              0.2076 1489.8130      0.1137          3.0148 0.5923 0.5701  0.9438         0.9320   0.9279
          100              0.2975 1707.5754      0.0722          3.1474 0.1890 0.2268  0.7509         0.7482   0.7780
          150              0.3660 1806.8267      0.0512          3.2440 0.1237 0.1784  0.6911         0.6820   0.7343
```

## Selected Cluster Profiles (`K-Means (k=3) + tfidf_svd_50_l2`)

```
 cluster_id  size  ham_count  spam_count majority_label  purity                                                                                               top_terms
          0   789        701          88            ham  0.8885                  net, com, lists, http, listinfo, sourceforge, razor, rpm, list, spamassassin, sf, fork
          1   392        384           8            ham  0.9796 linux, ilug, irish, maintainer, listmaster, subscription, group, users, www, information, mailman, list
          2   991         26         965           spam  0.9738                  click, free, email, com, removed, credit, remove, home, receive, business, http, money
```

## Unsupervised vs Supervised Comparison (Same 544 Hold-Out Emails)

```
             approach                                                   model                              preprocessing  silhouette    ari  purity  test_accuracy  test_precision  test_recall  test_f1
         Unsupervised                                K-Means (k=3, n_init=10)                            tfidf_svd_50_l2      0.1137 0.5923  0.9438         0.9320          0.9636       0.8947   0.9279
         Unsupervised                   Agglomerative (linkage=complete, k=5)                                  raw_tfidf      0.0068 0.4044  0.8485         0.9118          0.9467       0.8684   0.9059
         Unsupervised                        Gaussian Mixture (k=4, cov=diag)                                  raw_tfidf      0.0229 0.3556  0.8642         0.8621          0.9848       0.7293   0.8380
         Unsupervised                        DBSCAN (eps=0.5, min_samples=10)                            tfidf_svd_50_l2      0.4154 0.1349  0.8453         0.8676          0.8050       0.9624   0.8767
Unsupervised (no SVD)                                K-Means (k=3, n_init=10)                                  raw_tfidf      0.0216 0.1653  0.7343         0.7426          0.6694       0.9361   0.7806
           Supervised                               E2 TF-IDF + MultinomialNB                               TF-IDF (20k)         NaN    NaN     NaN         0.9835          0.9923       0.9737   0.9829
           Supervised E3-tuned TF-IDF + stopwords + MultinomialNB (alpha=0.1)       TF-IDF (20k) + stopwords (alpha=0.1)         NaN    NaN     NaN         0.9798          0.9885       0.9699   0.9791
           Supervised                      E1 CountVectorizer + MultinomialNB                      CountVectorizer (20k)         NaN    NaN     NaN         0.9798          0.9923       0.9662   0.9790
           Supervised                    E5 TF-IDF + stemming + MultinomialNB TF-IDF (20k) + stopwords + Porter stemming         NaN    NaN     NaN         0.9761          0.9810       0.9699   0.9754
           Supervised                          E7 TF-IDF + LogisticRegression                   TF-IDF (20k) + stopwords         NaN    NaN     NaN         0.9853          0.9886       0.9812   0.9849
           Supervised                   E3 TF-IDF + stopwords + MultinomialNB                   TF-IDF (20k) + stopwords         NaN    NaN     NaN         0.9798          0.9848       0.9737   0.9792
           Supervised            E4 TF-IDF + unigrams+bigrams + MultinomialNB        TF-IDF (30k, 1-2 grams) + stopwords         NaN    NaN     NaN         0.9853          0.9924       0.9774   0.9848
           Supervised                                 E6 TF-IDF + BernoulliNB        TF-IDF (20k) + stopwords, binarized         NaN    NaN     NaN         0.9485          0.9722       0.9211   0.9459
```
