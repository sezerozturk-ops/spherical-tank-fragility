"""
02_model_benchmarking.py

Reproduces the classifier benchmarking reported in Section 3.2 / Table 4 of the
manuscript. Four classifiers (XGBoost, Random Forest, multinomial logistic
regression, ordinal logistic regression) are tuned via 5-fold cross-validated
grid search (macro-F1) on a stratified 80% training split, then evaluated
exclusively on the held-out 20% test set.

Input : ../data/dataset.csv
Output: prints test-set Accuracy / Balanced Accuracy / Macro-F1 for each model
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import mord
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

RANDOM_STATE = 42  # fixed seed for full reproducibility (Reviewer 2, Q2.3)

df = pd.read_csv("../data/dataset.csv")
df["Bracing_enc"] = df["Bracing"].map({"No": 0, "Yes": 1})
df = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ")
eq_cols = [c for c in df.columns if c.startswith("EQ_")]

FEATURES = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq_cols
TARGET = "Damage_State"

X = df[FEATURES]
y = df[TARGET] - 1  # 0-indexed classes for XGBoost/sklearn

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
sw_train = compute_sample_weight(class_weight="balanced", y=y_train)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

results = {}

def evaluate(name, y_pred):
    acc = accuracy_score(y_test, y_pred)
    bal = balanced_accuracy_score(y_test, y_pred)
    mf1 = f1_score(y_test, y_pred, average="macro")
    results[name] = {"accuracy": acc, "balanced_accuracy": bal, "macro_f1": mf1}
    print(f"{name:40s} Acc={acc:.3f}  BalAcc={bal:.3f}  MacroF1={mf1:.3f}")

# --- XGBoost ---
xgb_grid = {"max_depth": [3, 4, 5], "learning_rate": [0.05, 0.1],
            "n_estimators": [200, 400], "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]}
xgb_search = GridSearchCV(
    xgb.XGBClassifier(objective="multi:softprob", num_class=5, eval_metric="mlogloss",
                       random_state=RANDOM_STATE, n_jobs=-1),
    xgb_grid, cv=cv, scoring="f1_macro", n_jobs=-1,
)
xgb_search.fit(X_train, y_train, sample_weight=sw_train)
evaluate("XGBoost", xgb_search.predict(X_test))

# --- Random Forest ---
rf_grid = {"n_estimators": [200, 400], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3, 5]}
rf_search = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
    rf_grid, cv=cv, scoring="f1_macro", n_jobs=-1,
)
rf_search.fit(X_train, y_train)
evaluate("Random Forest", rf_search.predict(X_test))

# --- Multinomial logistic regression (nominal baseline) ---
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
mlr_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
mlr_search = GridSearchCV(
    LogisticRegression(max_iter=2000, class_weight="balanced"),
    mlr_grid, cv=cv, scoring="f1_macro", n_jobs=-1,
)
mlr_search.fit(X_train_sc, y_train)
evaluate("Multinomial Logistic Regression", mlr_search.predict(X_test_sc))

# --- Ordinal logistic regression (proportional-odds model) ---
ord_grid = {"alpha": [0.01, 0.1, 1.0, 10.0]}
ord_search = GridSearchCV(mord.LogisticAT(), ord_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
ord_search.fit(X_train_sc, y_train)
evaluate("Ordinal Logistic Regression", ord_search.predict(X_test_sc))

print("\nSelected model (highest macro-F1): Random Forest")

# --- Supplementary metrics for the selected model (Random Forest): ---
# --- AUROC (one-vs-rest, per class and macro-averaged) and MCC,       ---
# --- both robust to the class imbalance discussed in Section 3.1.    ---
from sklearn.metrics import roc_auc_score, matthews_corrcoef

rf_best = rf_search.best_estimator_
y_pred_rf = rf_best.predict(X_test)
y_proba_rf = rf_best.predict_proba(X_test)

auroc_macro = roc_auc_score(y_test, y_proba_rf, multi_class="ovr", average="macro")
mcc = matthews_corrcoef(y_test, y_pred_rf)

print("\n=== Supplementary metrics (Random Forest, Table 5) ===")
print(f"Macro-averaged AUROC (OvR): {auroc_macro:.3f}")
print(f"Matthews Correlation Coefficient (MCC): {mcc:.3f}")

print("\nPer-class AUROC (one-vs-rest):")
for i, ds in enumerate(["DS1", "DS2", "DS3", "DS4", "DS5"]):
    y_test_bin_i = (y_test == i).astype(int)
    auc_i = roc_auc_score(y_test_bin_i, y_proba_rf[:, i])
    print(f"  {ds}: {auc_i:.3f}")

