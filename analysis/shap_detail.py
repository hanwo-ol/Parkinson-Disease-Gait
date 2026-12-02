"""Linear SHAP values, per participant, of the logistic regression with all gait features, age and sex.

Model as the "demo_gait" model of roc_demo_gait.py (same columns and order; median imputation, standardisation, clip +-10,
L2 logistic regression, 5-fold GroupKFold by participant). For a linear model, phi = coefficient x (z - mean z of the
training fold). Internal set: out-of-fold phi; external set: mean phi of the five fold models.
phi of the two columns of a pooled feature (leading-leg and opposite-leg stride) are summed; values are averaged per participant.
Only the gait features are written; the PD - HC difference in the age and sex contributions is printed.
Outputs: output/shap_phi_internal.csv, output/shap_phi_external.csv (participant x 896 pooled features, plus group y)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from stride_capped_common import load_feature_clinical_pair

warnings.filterwarnings("ignore")
dtr, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
dva, _ = load_feature_clinical_pair(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)
valid = [c for c in cols if dtr[c].notna().any()]
for c in valid:
    if c not in dva:
        dva[c] = np.nan
D, Dv = (np.c_[d["age"].to_numpy(float), (d["sex"] == "M").to_numpy(float)] for d in (dtr, dva))
X, Xv = np.c_[dtr[valid].to_numpy(float), D], np.c_[dva[valid].to_numpy(float), Dv]  # gait columns, then age and sex (as in roc_demo_gait.py)
y, yv = dtr.target_binary.to_numpy(), dva.target_binary.to_numpy()
s, sv = dtr.subject.to_numpy(), dva.subject.to_numpy()
pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv")
split2pooled = {**dict(zip(pl.Ipsi_col, pl.Feature)), **dict(zip(pl.Contra_col, pl.Feature))}
pooled_of = pd.Series([split2pooled.get(c, c) for c in valid], index=valid)

oof_phi, ext_phi = np.zeros_like(X), np.zeros_like(Xv)
for tr, te in GroupKFold(n_splits=5).split(X, y, groups=s):
    imp, scl = SimpleImputer(strategy="median"), StandardScaler()
    Z = np.clip(scl.fit_transform(imp.fit_transform(X[tr])), -10, 10)
    b = LogisticRegression(max_iter=1000, random_state=42).fit(Z, y[tr]).coef_[0]
    mu = Z.mean(0)
    oof_phi[te] = b * (np.clip(scl.transform(imp.transform(X[te])), -10, 10) - mu)
    ext_phi += b * (np.clip(scl.transform(imp.transform(Xv)), -10, 10) - mu) / 5

for where, (A, ids, yy) in {"internal": (oof_phi, s, y), "external": (ext_phi, sv, yv)}.items():
    P = pd.DataFrame(A, columns=valid + ["age", "sex"]).assign(s=ids).groupby("s").mean()
    lab = pd.Series(yy, index=ids).groupby(level=0).first().loc[P.index]
    demo = P[["age", "sex"]].sum(axis=1)
    print(where, "PD - HC difference in age + sex contribution (log-odds):",
          round(float(demo[lab == 1].mean() - demo[lab == 0].mean()), 3))
    P[valid].T.groupby(pooled_of).sum().T.assign(y=lab).to_csv(OUT / f"shap_phi_{where}.csv")
print("saved SHAP values:", len(set(s)), "internal and", len(set(sv)), "external participants")
