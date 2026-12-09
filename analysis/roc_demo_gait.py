"""Classification (Results, Classification; Supplementary Table S5).
Models: age + sex; gait features; age + sex + gait features; and a negative control in which the gait values are replaced
by indicators of the missing columns (which encode the leading side).
Each pooled feature enters as two columns (leading-leg and opposite-leg stride; 1,792 columns). Median imputation,
standardisation and clipping at +-10 are fitted on each training fold; L2 logistic regression; 5-fold GroupKFold by
participant (internal, out-of-fold); the five fold models averaged (external). Probabilities averaged per participant.
95% CIs of AUROC and of AUROC differences: paired bootstrap stratified by group (B = 2,000, seed 2026), models fixed;
DeLong test for the difference between age + sex and age + sex + gait.
Outputs: output/roc_demo_gait.csv, output/roc_demo_gait.json, output/roc_demo_gait_preds.csv (per-participant
probabilities, for Supplementary Figure S6)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV



def fit_predict(Xtr, ytr, Xva):
    imp, scl = SimpleImputer(strategy="median"), StandardScaler()
    A = np.clip(scl.fit_transform(imp.fit_transform(Xtr)), -10, 10)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(A, ytr)
    return clf.predict_proba(np.clip(scl.transform(imp.transform(Xva)), -10, 10))[:, 1]


def per_subject(subjects, y, prob):
    return (pd.DataFrame({"subject": subjects, "y_true": y, "prob": prob})
            .groupby("subject", sort=False).agg(y_true=("y_true", "first"), prob=("prob", "mean")).reset_index())


df_tr, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
df_va, _ = load_feature_clinical_pair(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)
valid = [c for c in cols if df_tr[c].notna().any()]
for c in valid:
    if c not in df_va:
        df_va[c] = np.nan
ytr, str_ = df_tr["target_binary"].to_numpy(), df_tr["subject"].to_numpy()
yva, sva = df_va["target_binary"].to_numpy(), df_va["subject"].to_numpy()
D_tr = np.c_[df_tr["age"].to_numpy(float), (df_tr["sex"] == "M").to_numpy(float)]
D_va = np.c_[df_va["age"].to_numpy(float), (df_va["sex"] == "M").to_numpy(float)]
G_tr, G_va = df_tr[valid].to_numpy(float), df_va[valid].to_numpy(float)
MODELS = {"demo": (D_tr, D_va), "gait": (G_tr, G_va), "demo_gait": (np.c_[G_tr, D_tr], np.c_[G_va, D_va]),
          # negative control: gait values replaced by indicators of which columns are missing (encode the leading side)
          "demo_missing": (np.c_[np.isnan(G_tr).astype(float), D_tr], np.c_[np.isnan(G_va).astype(float), D_va])}

P = {}
for k, (Xtr, Xva) in MODELS.items():
    oof = np.zeros(len(ytr)); ens = []
    for tr, va in GroupKFold(n_splits=5).split(Xtr, ytr, groups=str_):
        oof[va] = fit_predict(Xtr[tr], ytr[tr], Xtr[va])
        ens.append(fit_predict(Xtr[tr], ytr[tr], Xva))
    P[("internal", k)] = per_subject(str_, ytr, oof)
    P[("external", k)] = per_subject(sva, yva, np.mean(ens, axis=0))

def delong(y, p1, p2):
    """DeLong test for the difference between two correlated AUROCs (same participants) -> (z, two-sided P)."""
    from scipy import stats
    y = np.asarray(y); Pi, Ni = np.where(y == 1)[0], np.where(y == 0)[0]
    V10, V01, A = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        psi = (p[Pi][:, None] > p[Ni][None, :]) + 0.5 * (p[Pi][:, None] == p[Ni][None, :])
        A.append(psi.mean()); V10.append(psi.mean(1)); V01.append(psi.mean(0))
    S10, S01 = np.cov(np.vstack(V10)), np.cov(np.vstack(V01))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(Pi) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(Ni)
    z = (A[1] - A[0]) / np.sqrt(var)
    return float(z), float(2 * stats.norm.sf(abs(z)))


rng = np.random.default_rng(2026)
R, rows = {}, []
for s in ["internal", "external"]:
    base = P[(s, "demo")]
    for k in MODELS:
        assert (P[(s, k)].subject.values == base.subject.values).all()
    y = base.y_true.to_numpy()
    pr = {k: P[(s, k)].prob.to_numpy() for k in MODELS}
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    B = []
    for _ in range(2000):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        a = {k: roc_auc_score(y[idx], pr[k][idx]) for k in MODELS}
        B.append([a["demo"], a["gait"], a["demo_gait"], a["demo_gait"] - a["demo"], a["gait"] - a["demo"],
                  a["demo_missing"] - a["demo"]])
    B = np.array(B)
    ci = lambda j: [float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))]
    auc = {k: float(roc_auc_score(y, pr[k])) for k in MODELS}
    R[s] = {"n_pd": int(y.sum()), "n_hc": int((y == 0).sum()), "auc": auc,
            "ci": {"demo": ci(0), "gait": ci(1), "demo_gait": ci(2), "demo_missing": [np.nan, np.nan]},
            "delta_demo_gait": auc["demo_gait"] - auc["demo"], "delta_ci": ci(3),
            "delta_gait_vs_demo": auc["gait"] - auc["demo"], "delta_gait_vs_demo_ci": ci(4),
            "delta_missing_vs_demo": auc["demo_missing"] - auc["demo"], "delta_missing_vs_demo_ci": ci(5)}
    R[s]["delong_z"], R[s]["delong_p"] = delong(y, pr["demo"], pr["demo_gait"])
    for k in MODELS:
        rows.append({"set": s, "model": k, "AUROC": auc[k], "lo": R[s]["ci"][k][0], "hi": R[s]["ci"][k][1]})
    print(s, json.dumps(R[s], ensure_ascii=False))
pd.DataFrame(rows).to_csv(OUT / "roc_demo_gait.csv", index=False)
pd.concat([P[k].assign(set=k[0], model=k[1]) for k in P]).to_csv(OUT / "roc_demo_gait_preds.csv", index=False)
(OUT / "roc_demo_gait.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
