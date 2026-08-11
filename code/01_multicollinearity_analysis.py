"""
01_multicollinearity_analysis.py

Reproduces the variance inflation factor (VIF) analysis reported in Section 3.1
of the manuscript. Demonstrates that including a categorical tank-configuration
identifier (ModelNo) alongside the four physical structural parameters produces
exact (undefined/infinite) multicollinearity, motivating its exclusion from the
final feature set.

Input : ../data/dataset.csv
Output: prints VIF tables to stdout (full 7-feature set vs. corrected 6-feature set)
"""

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv("../data/dataset.csv")

# --- Encode categorical variables ---
df["Bracing_enc"] = df["Bracing"].map({"No": 0, "Yes": 1})
df["ModelNo_enc"] = df["Model_No"].astype("category").cat.codes
eq_map = {v: i for i, v in enumerate(df["Earthquake_Type"].unique())}
df["EQtype_enc"] = df["Earthquake_Type"].map(eq_map)

def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Compute VIF for each column of X (with an intercept term added internally)."""
    Xc = X.copy()
    Xc.insert(0, "const", 1.0)
    vifs = {}
    for i, col in enumerate(X.columns):
        vifs[col] = variance_inflation_factor(Xc.values, i + 1)
    return pd.Series(vifs)

# --- Full 7-feature set (as originally considered, including ModelNo) ---
features_full = [
    "Number_of_Columns", "Fill_Level", "Bracing_enc",
    "Period", "ModelNo_enc", "PGA", "EQtype_enc",
]
print("=== VIF: full 7-feature set (including ModelNo) ===")
print(compute_vif(df[features_full].astype(float)).round(2))
print()

# --- Corrected 6-feature set (ModelNo excluded) ---
features_corrected = [
    "Number_of_Columns", "Fill_Level", "Bracing_enc",
    "Period", "PGA", "EQtype_enc",
]
print("=== VIF: corrected feature set (ModelNo excluded) ===")
print(compute_vif(df[features_corrected].astype(float)).round(2))
