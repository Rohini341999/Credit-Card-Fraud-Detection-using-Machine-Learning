# Credit Card Fraud Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-006400)
![Notebook](https://img.shields.io/badge/Jupyter-notebook-F37626)

A complete fraud-detection study on the public credit-card transaction dataset. The
notebook compares classical models under realistic temporal splits, class imbalance,
SMOTE oversampling, outlier filtering, and class weighting.

> **Best model:** Random Forest on the full dataset — **87% F1**, followed by XGBoost at
> **84% F1**.

---

## Dataset

`creditcard.csv` — 284,807 transactions, 30 features:

- `Time` and `Amount` (raw),
- `V1`–`V28` (PCA components),
- `Class` — 492 frauds (0.172%), a strongly imbalanced target.

The CSV is not committed. Download it from the original Kaggle dataset and set
`DATASET_PATH` in the notebook.

## What the notebook does

1. **Data quality** — null/duplicate checks and target distribution.
2. **Outlier analysis** — boxplots and a z-score pass (`|z| > 3`) with an outlier flag
   per feature.
3. **Realistic splits** — random split, day-1 → day-2 split, and an hour-based split to
   test temporal generalisation.
4. **Models** — Logistic Regression, Random Forest, MLP, XGBoost, and Isolation Forest.
5. **Imbalance handling** — SMOTE, `class_weight='balanced'`, and outlier-filtered
   training sets.
6. **Evaluation** — accuracy, precision, recall, F1, and a model-comparison table.

## Selected results

| Setup | Result |
|-------|--------|
| Random Forest, full dataset | **0.87 F1** |
| XGBoost, full dataset | **0.84 F1** |
| Logistic Regression, day 1 → day 2 | 54% recall, 73% precision on fraud |
| SMOTE + RF / XGBoost | Similar F1 to the non-resampled versions |

The temporal split is the most honest test: performance drops sharply when the model
must generalise to later transactions, which is exactly the deployment scenario.

## Run it

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost seaborn matplotlib
jupyter notebook ML_Credit_Card_Fraud_Detection.ipynb
```

Update `DATASET_PATH` (the original points at Google Drive) and run the cells in order.
Evaluation logs are written to `./logs`.

## Repository contents

```
.
├── ML_Credit_Card_Fraud_Detection.ipynb   # analysis + models
└── KOLI.docx (2).pdf                     # written report
```

## Takeaway

Accuracy is misleading on a 0.17% fraud rate. Recall and F1 on the minority class, plus
a time-based validation split, are the metrics that matter.

## Author

**Rohini Narayan Koli** — MSc Artificial Intelligence, 2025.

- GitHub: [@Rohini341999](https://github.com/Rohini341999)

## Note

Academic coursework. The dataset is owned by its original publisher; check its licence
before reuse.
