# House Price Regression

Predicting house sale prices in Ames, Iowa with feature engineering and a log-transformed target.
Compared a mean-price baseline, Ridge, Random Forest and XGBoost with 5-fold CV on RMSE of log price.
Added features for total area, total bathrooms, house age and years since remodel.
Error analysis shows where the model fails: by price band, neighbourhood and sale condition.

## Dataset
Kaggle House Prices - Advanced Regression Techniques, `train.csv` (1,460 houses, 81 columns).
Download: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
(You need to join the competition to download.) Put `train.csv` in this folder.

## How to run
```
pip install pandas scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook house_prices.ipynb
```

## Approach
- Removed 2 known outliers (very large houses with very low price)
- Feature engineering: `TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`
- Target = log(SalePrice) because prices are right-skewed
- Missing categorical values filled with "None" (missing means the house does not have it, e.g. no pool)
- 80/20 split, all preprocessing inside a Pipeline, 5-fold CV
- Test results reported in dollars (RMSE, MAE) and R2

## Results
| Model | CV RMSE (log) |
|---|---|
| Baseline (mean) | 0.3963 |
| Ridge | 0.1118 |
| Random Forest | 0.1353 |
| XGBoost | 0.1130 |

Best model: Ridge. Test RMSE (log): 0.1234 | Test RMSE: $20,088 | MAE: $14,285 | R2: 0.927 | Median % error: 5.9%

Median % error by sale condition: Normal 5.9, Partial 4.1, Abnormal 9.6, Alloca 27.4 (few houses).

## Kaggle submission (`kaggle_submission.py`)
After the notebook I wanted to try the actual Kaggle competition, so this script trains on all of `train.csv` and predicts `test.csv`.
I added a few more features (quality grades as numbers, total porch area, quality x area, has pool/garage/basement),
took log of the skewed columns for the linear models, and tried 7 models. Then I averaged the best 4.

| Model | 5-fold CV RMSE (log) | Weight in blend |
|---|---|---|
| Lasso | 0.1104 | 0.50 |
| ElasticNet | 0.1107 | - |
| CatBoost | 0.1121 | 0.15 |
| XGBoost | 0.1121 | 0.20 |
| Gradient Boosting (huber loss) | 0.1126 | 0.15 |
| Ridge | 0.1133 | - |
| LightGBM | 0.1163 | - |
| **Blend** | **0.1069** | |

The weights are rounded from a least-squares fit on the CV predictions, so the blend score is a little optimistic.
Kaggle public leaderboard score (RMSLE): **0.12126**

```
python kaggle_submission.py   # needs: pip install lightgbm catboost xgboost scikit-learn pandas scipy
```

## Key findings
1. Errors are lowest for mid-priced houses and highest at the very cheap and very expensive end.
2. Abnormal sales (foreclosures) and partial sales (new builds) are hard to predict from house features alone.
3. Total area and overall quality explain most of the price.

## Limitations
- Data is from one city between 2006 and 2010, so it will not generalise to other markets as is.
- Test set is small (~290 houses), so error by neighbourhood is noisy.
