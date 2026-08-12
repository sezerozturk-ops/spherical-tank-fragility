"""
05_mle_confidence_intervals.py

Computes 95% confidence intervals for the lognormal fragility parameters
(theta, beta) estimated via maximum likelihood in 04_fragility_curve_estimation.py.

Optimization and the asymptotic covariance matrix are both computed in
log-space (ln(theta), ln(beta)) rather than directly on (theta, beta). This
guarantees physically valid (strictly positive) confidence bounds after
back-transformation (CI = exp(log-estimate +/- 1.96 * SE_log)), avoiding the
non-physical negative bounds that a direct normal approximation on (theta,
beta) can produce for small or boundary-adjacent samples.

Input : ../data/dataset.csv
Output: ../data/fragility_mle_results_with_CI.csv
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
import numdifftools as nd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

RANDOM_STATE = 42

df = pd.read_csv("../data/dataset.csv")
df["Bracing_enc"] = df["Bracing"].map({"No": 0, "Yes": 1})
df_dum = pd.get_dummies(df, columns=["Earthquake_Type"], prefix="EQ")
eq_cols = [c for c in df_dum.columns if c.startswith("EQ_")]
FEATURES = ["Number_of_Columns", "Fill_Level", "Bracing_enc", "Period", "PGA"] + eq_cols
X_full = df_dum[FEATURES]
y_full = df_dum["Damage_State"] - 1

rf = RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=3,
                             class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
oof_pred = cross_val_predict(rf, X_full, y_full, cv=cv, method="predict", n_jobs=-1)
df["DS_pred_OOF"] = oof_pred + 1

def neg_log_likelihood_logspace(log_params, pga, indicator):
    """Negative log-likelihood parameterized by (ln(theta), ln(beta)),
    which enforces theta, beta > 0 by construction."""
    log_theta, log_beta = log_params
    theta, beta = np.exp(log_theta), np.exp(log_beta)
    p = np.clip(norm.cdf(np.log(pga / theta) / beta), 1e-9, 1 - 1e-9)
    return -np.sum(indicator * np.log(p) + (1 - indicator) * np.log(1 - p))

def fit_mle_with_ci(pga, indicator):
    if indicator.sum() == 0 or indicator.sum() == len(indicator):
        return None
    x0 = [np.log(np.median(pga)), np.log(0.4)]
    res = minimize(neg_log_likelihood_logspace, x0=x0, args=(pga, indicator),
                    method="Nelder-Mead")
    if not res.success:
        return None
    log_theta_hat, log_beta_hat = res.x
    theta_hat, beta_hat = np.exp(log_theta_hat), np.exp(log_beta_hat)

    # Numerical Hessian in log-space at the optimum
    hess_fn = nd.Hessian(lambda p: neg_log_likelihood_logspace(p, pga, indicator))
    H = hess_fn(res.x)
    try:
        cov = np.linalg.inv(H)
        se_log_theta, se_log_beta = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se_log_theta, se_log_beta = np.nan, np.nan

    z = 1.959964  # 95% two-sided normal quantile
    return {
        "theta": theta_hat, "beta": beta_hat,
        "theta_CI_low": np.exp(log_theta_hat - z * se_log_theta),
        "theta_CI_high": np.exp(log_theta_hat + z * se_log_theta),
        "beta_CI_low": np.exp(log_beta_hat - z * se_log_beta),
        "beta_CI_high": np.exp(log_beta_hat + z * se_log_beta),
    }

results = []
for model_no, sub in df.groupby("Model_No"):
    pga = sub["PGA"].values
    for ds in [2, 3, 4, 5]:
        ind_fea = (sub["Damage_State"] >= ds).astype(int).values
        ind_ml = (sub["DS_pred_OOF"] >= ds).astype(int).values

        fea_fit = fit_mle_with_ci(pga, ind_fea)
        ml_fit = fit_mle_with_ci(pga, ind_ml)

        row = {"Model": model_no, "DS": f"DS{ds}"}
        if fea_fit:
            row.update({f"FEA_{k}": v for k, v in fea_fit.items()})
        if ml_fit:
            row.update({f"ML_{k}": v for k, v in ml_fit.items()})
        results.append(row)

res_df = pd.DataFrame(results)
res_df.to_csv("../data/fragility_mle_results_with_CI.csv", index=False)

pd.set_option("display.width", 160)
cols_show = ["Model", "DS", "FEA_theta", "FEA_theta_CI_low", "FEA_theta_CI_high",
             "FEA_beta", "FEA_beta_CI_low", "FEA_beta_CI_high"]
print(res_df[[c for c in cols_show if c in res_df.columns]].round(3).to_string())

res_df["FEA_theta_CI_width_pct"] = (res_df["FEA_theta_CI_high"] - res_df["FEA_theta_CI_low"]) / res_df["FEA_theta"] * 100
res_df["FEA_beta_CI_width_pct"] = (res_df["FEA_beta_CI_high"] - res_df["FEA_beta_CI_low"]) / res_df["FEA_beta"] * 100
print("\nAverage 95% CI width (% of point estimate):")
print("theta:", res_df["FEA_theta_CI_width_pct"].mean().round(1))
print("beta: ", res_df["FEA_beta_CI_width_pct"].mean().round(1))
print("\nAny negative lower bounds? theta:", (res_df["FEA_theta_CI_low"] < 0).any(),
      " beta:", (res_df["FEA_beta_CI_low"] < 0).any())
