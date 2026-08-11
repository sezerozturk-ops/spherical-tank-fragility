"""
03_feature_importance.py

Reproduces the three-method feature-importance comparison reported in Section
3.4 / Section 4.3 of the manuscript (Gini, permutation, and SHAP importance)
for the selected Random Forest model.

Input : ../data/dataset.csv
Output: prints Gini / permutation / SHAP importance rankings to stdout
"""

import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

RANDOM_STATE = 42

df = pd.read_csv("../data/dataset.csv")
df["Bracing_enc"] = df["Bracing"].map({"No": 0, "Yes": 1})
df = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ")
eq_cols = [c for c in df.columns if c.startswith("EQ_")]

FEATURES = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq_cols
X = df[FEATURES]
y = df["Damage_State"] - 1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# Best hyperparameters from 02_model_benchmarking.py
rf = RandomForestClassifier(
    n_estimators=400, max_depth=10, min_samples_leaf=3,
    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
)
rf.fit(X_train, y_train)

# --- 1. Gini (impurity-based) importance ---
gini_imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("=== Gini importance ===")
print(gini_imp.round(4), "\n")

# --- 2. Permutation importance (test set) ---
perm = permutation_importance(
    rf, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE,
    scoring="f1_macro", n_jobs=-1,
)
perm_imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
print("=== Permutation importance (test set, macro-F1 drop) ===")
print(perm_imp.round(4), "\n")

# --- 3. SHAP importance ---
explainer = shap.TreeExplainer(rf)
shap_values = np.array(explainer.shap_values(X_test))
mean_abs_shap = (
    np.abs(shap_values).mean(axis=(0, 2)) if shap_values.ndim == 3
    else np.abs(shap_values).mean(axis=0)
)
shap_imp = pd.Series(mean_abs_shap, index=FEATURES).sort_values(ascending=False)
print("=== SHAP importance (mean |SHAP value|) ===")
print(shap_imp.round(4))
