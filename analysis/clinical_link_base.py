"""Clinical associations of upper-arm rotation in patients (Supplementary Table S4).
armrot = participant mean of (arm_rot_l_mean + arm_rot_r_mean) / 2 (pooled features, mean over strides).
Internal set: MDS-UPDRS part III total, upper-limb subtotal, H&Y. External set: total, upper-limb subtotal, upper-limb
rigidity (3.3, both arms), posture (3.13), H&Y and, post hoc, disease duration (analysis_sets/clinical_extra.csv).
Age-adjusted partial Spearman correlation (ranks, residuals on the rank of age), 95% CI by Fisher z.
Output: output/clinical_link_base.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name

num = lambda s: pd.to_numeric(s, errors="coerce")


def armrot(feat, clin):
    df, cols = load_feature_clinical_pair(feat, clin)
    w = {}
    for ipsi, contra, joint, side in find_ipsi_contra_pairs(cols):
        nm = pooled_feature_name(ipsi, contra, joint, side)
        if nm in ("arm_rot_l_mean", "arm_rot_r_mean"):
            w[nm] = df[ipsi].fillna(df[contra])
    w = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values, age=df.age.values).groupby("subject").mean()
    w["armrot"] = w[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    return w[w.y == 1]


def pspear(x, y, z):
    d = pd.concat([x.rename("x"), y.rename("y"), z.rename("z")], axis=1).dropna()
    R = d.rank(); Z = np.c_[np.ones(len(R)), R.z]
    rx = R.x - Z @ np.linalg.lstsq(Z, R.x, rcond=None)[0]; ry = R.y - Z @ np.linalg.lstsq(Z, R.y, rcond=None)[0]
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p), len(d)


def pspear_ci(r, n, k=1):
    """95% CI of a partial correlation by Fisher z, with k covariates (standard error 1/sqrt(n - 3 - k))."""
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3 - k)
    return float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se))


# ---------------------------------------------------------------- internal set
ti = armrot(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
ci = pd.read_csv(TRAIN_CLINICAL_CSV).set_index("subject")
ti["UPDRS_total"] = num(ci.UPDRS).reindex(ti.index)
ti["HY"] = num(ci.HY_stage).reindex(ti.index).where(lambda v: v.between(1, 5))
X = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject")
ti["UPDRS_upper"] = X.updrs3_upper.reindex(ti.index)

# ---------------------------------------------------------------- external set
te = armrot(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)
for c in ("updrs3_total", "updrs3_upper", "rigidity_upper", "posture_3_13", "hy_stage", "disease_duration_y"):
    te[c] = X[c].reindex(te.index)
te = te.rename(columns={"updrs3_total": "UPDRS_total", "updrs3_upper": "UPDRS_upper",
                        "rigidity_upper": "rigidity_arm_3_3", "hy_stage": "HY"})

rows = []
for sname, t, clins in [("internal", ti, ["UPDRS_total", "UPDRS_upper", "HY"]),
                        ("external", te, ["UPDRS_total", "UPDRS_upper", "rigidity_arm_3_3", "posture_3_13", "HY", "disease_duration_y"])]:
    for c in clins:
        r, p, n = pspear(t.armrot, t[c], t.age)
        lo, hi = pspear_ci(r, n)
        rows.append({"set": sname, "clinical": c, "n": n, "rho_age_adj": r, "ci_low": lo, "ci_high": hi, "p": p})
res = pd.DataFrame(rows)
res.to_csv(OUT / "clinical_link_base.csv", index=False)
print(f"PD n: internal {len(ti)}, external {len(te)}")
print(res.round(3).to_string(index=False))
