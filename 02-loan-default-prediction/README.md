# Loan Default Prediction

Predicting whether a loan applicant will default, on an imbalanced dataset (~22% defaults).
Handled imbalance with class weights and compared models on PR-AUC using 5-fold stratified CV, with a majority-class baseline first.
The decision threshold is chosen from out-of-fold predictions on the training set, not the test set.
SHAP is used to explain the model globally and for a single applicant.

## Dataset
Credit Risk Dataset, ~32,500 loans, 12 columns. Target: `loan_status` (1 = default).
Download: https://www.kaggle.com/datasets/laotse/credit-risk-dataset
Put `credit_risk_dataset.csv` in this folder.

## How to run
```
pip install pandas scikit-learn xgboost shap matplotlib seaborn jupyter
jupyter notebook loan_default.ipynb
```

## Approach
- Removed duplicates and impossible values (age > 100, employment length > 60 years)
- Missing `loan_int_rate` and `person_emp_length` imputed with the median inside the Pipeline
- Stratified 80/20 split, 5-fold CV on train
- Baseline -> Logistic Regression -> Random Forest -> XGBoost (`scale_pos_weight` for imbalance)
- Threshold chosen to maximise F1 on out-of-fold train predictions
- SHAP beeswarm (global) and waterfall (single applicant)

Metric: PR-AUC (average precision), because it focuses on the minority class. ROC-AUC reported as well.

## Results
| Model | CV PR-AUC | CV ROC-AUC |
|---|---|---|
| Baseline (always repay) | 0.219 | 0.500 |
| Logistic Regression | 0.719 ± 0.012 | 0.870 |
| Random Forest | 0.880 ± 0.004 | 0.930 |
| XGBoost | 0.900 ± 0.003 | 0.946 |

Test PR-AUC: **0.910** | Test ROC-AUC: **0.952** | Threshold: 0.729 | Default recall: 0.74 (precision 0.97)

32,581 rows loaded, 32,409 after removing duplicates and impossible values; default rate 21.9%.

## Key findings
1. Loan amount as a share of income is the strongest driver of default.
2. Renters default far more often than home owners or people with a mortgage.
3. Loan grade and interest rate add strong signal on top of income.

## Limitations
- `loan_grade` and `loan_int_rate` are set by the lender, so the model partly learns the lender's own risk rating.
- No time information, so I could not do a time-based split.
