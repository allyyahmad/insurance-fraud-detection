# Insurance Claim Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end machine-learning pipeline that flags potentially fraudulent auto-insurance claims, so investigators can prioritise which claims to review. Particular care is taken over **evaluation hygiene**: no preprocessing step, resampling step or model choice ever sees the test set.

**Result on the held-out test set:** the model catches **86% of fraudulent claims** (42 of 49) with **ROC-AUC 0.85** and **fraud-class F1 0.73**.

<p align="center">
  <img src="assets/test_evaluation.png" alt="Confusion matrix, ROC curve and precision-recall curve on the test set" width="100%">
</p>

## Dataset

1,000 auto-insurance claims with 38 attributes covering the policy, the insured person, the incident, the claim amounts and the vehicle. About **24.7% of claims are fraudulent**.

## Approach

1. **EDA.** Fraud rate by category and claim-amount distributions. Two attributes stand out immediately: *incident severity* and the insured's *hobbies*.
2. **Cleaning and feature engineering:**
   - drop unique identifiers (`policy_number`, `incident_location`, `insured_zip`)
   - parse `?` as missing and fill with an explicit `Unknown` category
   - keep `None` in `authorities_contacted` as a real category
   - engineer policy tenure, vehicle age *at the incident date*, claim per vehicle, claim-component shares and a night-time flag
3. **Leakage-free pipeline.** The data is split first (stratified 80/20). One-hot encoding, scaling and **SMOTE** oversampling all live inside an `imblearn` pipeline, so SMOTE only ever runs on the training folds during cross-validation.
4. **Model selection.** 8 classifiers are compared with stratified 5-fold CV on ROC-AUC and average precision. The best is tuned with `GridSearchCV`.
5. **Threshold tuning.** The threshold is chosen from out-of-fold predictions on the training set (0.28 instead of the default 0.5), trading some precision for recall.
6. **Final evaluation.** A single evaluation on the untouched test set, followed by permutation importance.

## Results

**Cross-validation (training set, 5 folds)**

| Model | ROC-AUC | Avg precision | F1 |
|---|---|---|---|
| **XGBoost** | **0.861** | **0.678** | 0.694 |
| Gradient Boosting | 0.859 | 0.624 | 0.705 |
| AdaBoost | 0.855 | 0.632 | 0.672 |
| Logistic Regression | 0.851 | 0.633 | 0.678 |
| Decision Tree (depth 4) | 0.850 | 0.625 | 0.718 |
| Random Forest | 0.844 | 0.593 | 0.491 |
| SVM (RBF) | 0.803 | 0.541 | 0.479 |
| K-Nearest Neighbours | 0.581 | 0.295 | 0.415 |

**Held-out test set: tuned XGBoost at threshold 0.28**

| ROC-AUC | Accuracy | Precision (fraud) | Recall (fraud) | F1 (fraud) |
|---|---|---|---|---|
| 0.848 | 0.845 | 0.636 | 0.857 | 0.730 |

<p align="center">
  <img src="assets/fraud_rate_by_category.png" alt="Fraud rate by category" width="100%">
</p>

<p align="center">
  <img src="assets/feature_importance.png" alt="Permutation importance" width="60%">
</p>

### Key findings
- **Incident severity dominates.** *Major Damage* claims are fraudulent about 60% of the time, against a 25% base rate.
- **Hobbies are the second signal.** Chess and cross-fit players show fraud rates of around 75–80%. This is almost certainly an artefact of the dataset, which is likely synthetic, and it is flagged as such rather than treated as a real insight.
- **A simple model is nearly as good.** Because the signal is so concentrated, a depth-4 decision tree is within 0.01 ROC-AUC of XGBoost, which would be a strong, explainable option in practice.

### What changed from the first version
The original notebook selected features and imputed values on the full dataset, applied SMOTE *before* cross-validation, and picked the best model by its test score. That inflated the CV F1 to 0.89 while the real test F1 was 0.65. Rebuilding the pipeline without leakage gives honest estimates, and threshold tuning lifts the test F1 to **0.73**.

## Project structure

```
├── insurance_fraud_detection.ipynb   # Full analysis: EDA → pipeline → model selection → evaluation
├── assets/                           # Figures used in this README
├── data/                             # insurance_claims.csv goes here (not committed)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/allyyahmad/insurance-fraud-detection.git
cd insurance-fraud-detection
pip install -r requirements.txt
```

Download `insurance_claims.csv` from Kaggle's [Auto Insurance Claims Data](https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data), place it in `data/`, and run the notebook.

## License

[MIT](LICENSE)
