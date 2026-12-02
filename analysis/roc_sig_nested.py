"""Classification with the significant features only (Supplementary Table S5, Supplementary Figure S5).
Same procedure as roc_demo_gait.py. Internal set: in each training fold the 896 mixed models and the FDR correction are
refitted on the training-fold participants only, and the selected features (both columns, plus age and sex) form that
fold's model. External set: the 42 features selected on the whole internal set; the five fold models are refitted on these
columns and averaged. Paired bootstrap stratified by group (B = 2,000, seed 2026); DeLong tests.
Outputs: output/roc_sig_nested.json, output/roc_sig_nested_folds.csv, output/roc_sig_nested_preds.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests
from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from stride_capped_common import load_stride_capped
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import fit_pooled
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ---- copied unchanged from roc_demo_gait.py (Figure 5a); importing it would re-run that script
def fit_predict(Xtr, ytr, Xva):
    imp, scl = SimpleImputer(strategy="median"), StandardScaler()
    A = np.clip(scl.fit_transform(imp.fit_transform(Xtr)), -10, 10)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(A, ytr)
    return clf.predict_proba(np.clip(scl.transform(imp.transform(Xva)), -10, 10))[:, 1]


def per_subject(subjects, y, prob):
    return (pd.DataFrame({"subject": subjects, "y_true": y, "prob": prob})
            .groupby("subject", sort=False).agg(y_true=("y_true", "first"), prob=("prob", "mean")).reset_index())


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



warnings.filterwarnings("ignore")
df_tr, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
df_va, _ = load_feature_clinical_pair(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)
valid = [c for c in cols if df_tr[c].notna().any()]
for c in valid:
    if c not in df_va:
        df_va[c] = np.nan
ytr, str_ = df_tr["target_binary"].to_numpy(), df_tr["subject"].to_numpy()
yva, sva = df_va["target_binary"].to_numpy(), df_va["subject"].to_numpy()
demo = lambda d: np.c_[d["age"].to_numpy(float), (d["sex"] == "M").to_numpy(float)]
D_tr, D_va = demo(df_tr), demo(df_va)

lmm_df, lmm_cols = load_stride_capped()
pairs = find_ipsi_contra_pairs(lmm_cols)
assert len(pairs) == 896


def select(subjects):
    """BH-FDR q < 0.05 pooled features among the 896, fitted on these subjects only -> list of (ipsi_col, contra_col)."""
    d = lmm_df[lmm_df.subject.isin(subjects)]
    p = []
    for ic, cc, _, _ in pairs:
        r = fit_pooled(d, ic, cc)
        p.append(1.0 if r is None else r["p_value"])
    rej = multipletests(np.nan_to_num(np.array(p), nan=1.0), method="fdr_bh")[0]
    return [(pairs[i][0], pairs[i][1]) for i in np.where(rej)[0]]


def cols_of(sel):
    return [c for ic, cc in sel for c in (ic, cc) if c in valid]


full_lmm = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv")
sel_all = list(full_lmm.loc[full_lmm.FDR_sig_pooled_Q05, ["Ipsi_col", "Contra_col"]].itertuples(index=False, name=None))
assert len(sel_all) == 42
C_all = cols_of(sel_all)

oof = np.zeros(len(ytr)); ens = []; fold_rows = []
for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(df_tr, ytr, groups=str_)):
    sel = select(set(str_[tr]))
    C = cols_of(sel)
    Xtr = np.c_[df_tr[C].to_numpy(float), D_tr] if C else D_tr
    oof[va] = fit_predict(Xtr[tr], ytr[tr], Xtr[va])
    ens.append(fit_predict(np.c_[df_tr[C_all].to_numpy(float), D_tr][tr], ytr[tr], np.c_[df_va[C_all].to_numpy(float), D_va]))
    shoulder = sum(ic.startswith(("arm_rot", "arm_add", "arm_flex")) for ic, _ in sel)
    fold_rows.append({"fold": k + 1, "n_train_subjects": len(set(str_[tr])), "n_selected": len(sel), "n_shoulder": shoulder,
                      "overlap_with_42": len(set(sel) & set(sel_all))})
    print(fold_rows[-1], flush=True)
pd.DataFrame(fold_rows).to_csv(OUT / "roc_sig_nested_folds.csv", index=False)

P_sig = {"internal": per_subject(str_, ytr, oof), "external": per_subject(sva, yva, np.mean(ens, axis=0))}
ref = json.loads((OUT / "roc_demo_gait.json").read_text(encoding="utf-8"))

# demo and demo_gait predictions, recomputed exactly as in roc_demo_gait.py (deterministic) for paired comparisons
G_tr, G_va = df_tr[valid].to_numpy(float), df_va[valid].to_numpy(float)
P = {}
for name, (Xtr, Xva) in {"demo": (D_tr, D_va), "demo_gait": (np.c_[G_tr, D_tr], np.c_[G_va, D_va])}.items():
    o = np.zeros(len(ytr)); e = []
    for tr, va in GroupKFold(n_splits=5).split(Xtr, ytr, groups=str_):
        o[va] = fit_predict(Xtr[tr], ytr[tr], Xtr[va]); e.append(fit_predict(Xtr[tr], ytr[tr], Xva))
    P[("internal", name)] = per_subject(str_, ytr, o); P[("external", name)] = per_subject(sva, yva, np.mean(e, axis=0))

pd.concat([P[(s_, "demo")].assign(set=s_, model="demo") for s_ in ("internal", "external")]
          + [P_sig[s_].assign(set=s_, model="demo_sig") for s_ in ("internal", "external")]
          + [P[(s_, "demo_gait")].assign(set=s_, model="demo_gait") for s_ in ("internal", "external")]
          ).to_csv(OUT / "roc_sig_nested_preds.csv", index=False)   # per-subject probabilities for the supplementary ROC figure

rng = np.random.default_rng(2026); R = {}
for s in ("internal", "external"):
    base = P[(s, "demo")]
    assert (P_sig[s].subject.values == base.subject.values).all() and (P[(s, "demo_gait")].subject.values == base.subject.values).all()
    y = base.y_true.to_numpy()
    pr = {"demo": base.prob.to_numpy(), "demo_sig": P_sig[s].prob.to_numpy(), "demo_gait": P[(s, "demo_gait")].prob.to_numpy()}
    auc = {k: float(roc_auc_score(y, v)) for k, v in pr.items()}
    assert abs(auc["demo"] - ref[s]["auc"]["demo"]) < 1e-9 and abs(auc["demo_gait"] - ref[s]["auc"]["demo_gait"]) < 1e-9
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]; B = []
    for _ in range(2000):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        a = {k: roc_auc_score(y[idx], v[idx]) for k, v in pr.items()}
        B.append([a["demo"], a["demo_sig"], a["demo_gait"], a["demo_sig"] - a["demo"], a["demo_sig"] - a["demo_gait"]])
    B = np.array(B); ci = lambda j: [float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))]
    R[s] = {"n_pd": int(y.sum()), "n_hc": int((y == 0).sum()), "auc": auc,
            "ci": {"demo": ci(0), "demo_sig": ci(1), "demo_gait": ci(2)},
            "delta_sig_vs_demo": auc["demo_sig"] - auc["demo"], "delta_sig_vs_demo_ci": ci(3),
            "delta_sig_vs_all": auc["demo_sig"] - auc["demo_gait"], "delta_sig_vs_all_ci": ci(4),
            "delong_p_sig_vs_demo": delong(y, pr["demo"], pr["demo_sig"])[1],
            "delong_p_sig_vs_all": delong(y, pr["demo_gait"], pr["demo_sig"])[1]}
    print(s, json.dumps(R[s]), flush=True)
R["folds"] = fold_rows; R["n_external_features_pooled"] = len(sel_all)
(OUT / "roc_sig_nested.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print("saved")
