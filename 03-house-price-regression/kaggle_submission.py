# House Prices - Kaggle submission
# Trains a few models on train.csv, checks them with 5-fold CV and averages the best ones.
# Output: submission.csv (upload this to Kaggle)

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, FunctionTransformer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# ---------- 1. load data ----------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# same 2 outliers as in the notebook (huge houses sold very cheap)
train = train[~((train["GrLivArea"] > 4000) & (train["SalePrice"] < 300000))]

# Kaggle scores on log price, so I train on log price too
y = np.log1p(train["SalePrice"])


# ---------- 2. features ----------
def add_features(df):
    df = df.copy()
    # Utilities and Street are almost the same value for every house, PoolQC is mostly empty
    df = df.drop(columns=["Id", "Utilities", "Street", "PoolQC"])
    if "SalePrice" in df.columns:
        df = df.drop(columns="SalePrice")

    # these are codes / months, not real numbers
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    df["MoSold"] = df["MoSold"].astype(str)
    df["YrSold"] = df["YrSold"].astype(str)

    # quality columns as numbers (Ex is best, Po is worst, missing = house doesn't have it)
    quality = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
    qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                 "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond"]
    for col in qual_cols:
        df[col + "_num"] = df[col].map(quality).fillna(0)

    df["TotalSF"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"].fillna(0) + 0.5 * df["BsmtHalfBath"].fillna(0))
    df["TotalPorch"] = (df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"]
                        + df["ScreenPorch"] + df["WoodDeckSF"])
    df["HouseAge"] = df["YrSold"].astype(int) - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"].astype(int) - df["YearRemodAdd"]

    # big + high quality houses are worth a lot more than either alone
    df["QualSF"] = df["OverallQual"] * df["TotalSF"]
    df["QualGrLiv"] = df["OverallQual"] * df["GrLivArea"]

    # yes/no columns
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["Has2nd"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"].fillna(0) > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    return df


X = add_features(train)
X_test = add_features(test)

cat_cols = X.select_dtypes("object").columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

# columns with a long right tail get log1p for the linear models (skew checked on train only)
skewed_cols = []
for col in num_cols:
    if X[col].min() >= 0 and abs(X[col].skew()) > 0.75:
        skewed_cols.append(col)
normal_cols = [c for c in num_cols if c not in skewed_cols]
print("skewed columns:", len(skewed_cols))


# ---------- 3. preprocessing ----------
# missing text value usually means "none" (no alley, no garage...)
cat_pipe = Pipeline([
    ("imp", SimpleImputer(strategy="constant", fill_value="None")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
])

# linear models need scaled + less skewed numbers
linear_prep = ColumnTransformer([
    ("skewed", Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("log", FunctionTransformer(np.log1p)),
                         ("scale", RobustScaler())]), skewed_cols),
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("scale", RobustScaler())]), normal_cols),
    ("cat", cat_pipe, cat_cols),
])

# tree models don't care about scale
tree_prep = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", cat_pipe, cat_cols),
])


# ---------- 4. models ----------
models = {
    "Ridge": Pipeline([("prep", linear_prep), ("model", Ridge(alpha=15))]),
    "Lasso": Pipeline([("prep", linear_prep), ("model", Lasso(alpha=0.0005, max_iter=50000))]),
    "ElasticNet": Pipeline([("prep", linear_prep),
                            ("model", ElasticNet(alpha=0.0008, l1_ratio=0.5, max_iter=50000))]),
    "GradientBoosting": Pipeline([("prep", tree_prep),
                                  ("model", GradientBoostingRegressor(n_estimators=3000, learning_rate=0.02, max_depth=4,
                                                                      max_features="sqrt", min_samples_leaf=15,
                                                                      subsample=0.8, loss="huber", random_state=42))]),
    "XGBoost": Pipeline([("prep", tree_prep),
                         ("model", XGBRegressor(n_estimators=3000, learning_rate=0.01, max_depth=4, subsample=0.7,
                                                colsample_bytree=0.4, min_child_weight=2, reg_alpha=0.005,
                                                random_state=42, n_jobs=-1))]),
    "LightGBM": Pipeline([("prep", tree_prep),
                          ("model", LGBMRegressor(n_estimators=4000, learning_rate=0.01, num_leaves=8,
                                                  min_child_samples=10, subsample=0.8, subsample_freq=1,
                                                  colsample_bytree=0.3, random_state=42, verbose=-1))]),
    # allow_writing_files=False, otherwise parallel CV crashes on the catboost_info folder
    "CatBoost": Pipeline([("prep", tree_prep),
                          ("model", CatBoostRegressor(iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=3,
                                                      random_seed=42, verbose=0, allow_writing_files=False))]),
}


# ---------- 5. cross validation ----------
def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_preds = {}
results = []
for name, model in models.items():
    # out-of-fold predictions: every house is predicted by a model that did not see it
    cv_preds[name] = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
    score = rmse(y, cv_preds[name])
    results.append([name, round(score, 4)])
    print(name, "CV RMSE (log):", round(score, 4))

results = pd.DataFrame(results, columns=["model", "cv_rmse_log"]).sort_values("cv_rmse_log")
print(results)


# ---------- 6. blend ----------
# Lasso was the best single model, the 3 boosting models make different mistakes so they help.
# Weights are rounded from a least-squares fit on the CV predictions
# (that fit gave Ridge, ElasticNet and LightGBM a weight of 0, so they are left out).
weights = {"Lasso": 0.5, "GradientBoosting": 0.15, "XGBoost": 0.2, "CatBoost": 0.15}

blend_cv = 0
for name, w in weights.items():
    blend_cv = blend_cv + w * cv_preds[name]
print("blend CV RMSE (log):", round(rmse(y, blend_cv), 4))


# ---------- 7. train on all data and predict test ----------
test_pred = 0
for name, w in weights.items():
    models[name].fit(X, y)
    test_pred = test_pred + w * models[name].predict(X_test)

preds = np.expm1(test_pred)       # back from log to dollars
preds = np.clip(preds, 1, None)   # Kaggle takes log of the price, so no 0 or negative values

submission = pd.DataFrame({"Id": test["Id"], "SalePrice": preds})

# quick checks before saving
sample = pd.read_csv("sample_submission.csv")
assert len(submission) == 1459
assert list(submission.columns) == ["Id", "SalePrice"]
assert submission["Id"].equals(sample["Id"])
assert submission["SalePrice"].isna().sum() == 0

submission.to_csv("submission.csv", index=False)
print("saved submission.csv", submission.shape)
print(submission.head())
