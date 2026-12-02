# Telco Customer Churn Prediction

Predicting which telecom customers are likely to cancel their service, so the retention team can contact them first.
Compared a majority-class baseline, Logistic Regression, Random Forest and XGBoost using 5-fold stratified CV and ROC-AUC.
All preprocessing is inside a scikit-learn Pipeline, so nothing from the test set leaks into training.
Ends with the main churn drivers (permutation importance) and three retention recommendations.

## Dataset
IBM Telco Customer Churn, 7,043 customers, 21 columns.
Download: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in this folder.

## How to run
```
pip install pandas scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook telco_churn.ipynb
```

## Approach
- Fixed `TotalCharges` (blank for customers with 0 tenure, filled with 0)
- EDA: churn by contract, tenure, monthly charges, payment method, internet service, tech support
- Stratified 80/20 train/test split
- Baseline -> Logistic Regression -> Random Forest -> XGBoost, 5-fold CV on train
- Best model scored once on the test set (classification report, confusion matrix, ROC curve)

Metric: ROC-AUC, plus recall/F1 for the churn class. Only ~26% of customers churn, so accuracy alone is misleading.

## Results
| Model | CV ROC-AUC | CV F1 | CV Recall |
|---|---|---|---|
| Baseline (always No) | 0.500 | 0.000 | 0.000 |
| Logistic Regression | 0.846 ± 0.012 | 0.628 | 0.801 |
| Random Forest | 0.845 ± 0.009 | 0.629 | 0.724 |
| XGBoost | 0.846 ± 0.012 | 0.590 | 0.530 |

Best model: Logistic Regression. Test ROC-AUC: **0.842** | Churn recall: 0.78 | Churn precision: 0.50 | Churn F1: 0.61 | Accuracy: 0.74 (1,409 test customers)

## Key findings
1. Month-to-month customers churn much more than 1-2 year contract customers.
2. Most churn happens in the first year of tenure.
3. Fiber optic and electronic check customers have the highest churn rates.

## Limitations
- Single snapshot of data, so it cannot capture how customer behaviour changes over time.
- Threshold is left at 0.5; in practice it should be set based on the cost of a retention offer.
