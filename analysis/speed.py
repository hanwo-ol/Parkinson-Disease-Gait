"""Gait speed, internal set (Results, Sensitivity analyses; Supplementary Table S3).
Stride speed = horizontal pelvis displacement / stride duration (.mot files; strides of the primary analysis), mean per
participant; PD vs HC by Welch t test; armrot ~ group + age + sex (+ speed), participant-level OLS, for the mean of both
arms and for each arm. The external set is in quick_checks.py (B).
Output: output/speed_internal.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name

df, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
w = {}
for ipsi, contra, joint, side in find_ipsi_contra_pairs(cols):
    nm = pooled_feature_name(ipsi, contra, joint, side)
    if nm in ("arm_rot_l_mean", "arm_rot_r_mean"):
        w[nm] = df[ipsi].fillna(df[contra])
t = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values, age=df.age.values,
                           male=(df.sex == "M").astype(float).values).groupby("subject").mean()
t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)

st = pd.read_csv(STRIDE_SERIES_INTERNAL)
st = st[st.subject.isin(t.index) & (st.stride_index <= 2)]


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_mot(p):
    lines = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


spd, missing = {}, 0
for (s, tr), g in st.groupby(["subject", "trial"]):
    p = site_dir(s) / f"{tr}.mot"
    if not p.exists():
        missing += 1; continue
    m = read_mot(p)
    for _, r in g.iterrows():
        w_ = m[(m.time >= r.t_start) & (m.time <= r.t_end)]
        if len(w_) < 10:
            continue
        d = np.hypot(w_.pelvis_tx.iloc[-1] - w_.pelvis_tx.iloc[0], w_.pelvis_tz.iloc[-1] - w_.pelvis_tz.iloc[0])
        spd.setdefault(s, []).append(d / (r.t_end - r.t_start))
e = t.join(pd.Series({k: float(np.mean(v)) for k, v in spd.items()}, name="speed"), how="inner")
pd_, hc = e[e.y == 1].speed, e[e.y == 0].speed
S = {"n": int(len(e)), "n_pd": int((e.y == 1).sum()), "n_hc": int((e.y == 0).sum()), "missing_trials": missing,
     "speed_PD": [float(pd_.mean()), float(pd_.std())], "speed_HC": [float(hc.mean()), float(hc.std())],
     "speed_p_welch": float(stats.ttest_ind(pd_, hc, equal_var=False).pvalue),
     "rho_speed_armrot_all": [float(x) for x in stats.spearmanr(e.speed, e.armrot)]}
for out in ("armrot", "arm_rot_l_mean", "arm_rot_r_mean"):
    S[out] = {}
    for lab, rhs in (("no_speed", "y + age + male"), ("with_speed", "y + age + male + speed")):
        fit = smf.ols(f"{out} ~ {rhs}", e).fit()
        lo, hi = fit.conf_int().loc["y"]
        S[out][lab] = {"beta_group": float(fit.params["y"]), "ci": [float(lo), float(hi)], "p": float(fit.pvalues["y"]),
                       **({"beta_speed": float(fit.params["speed"]), "p_speed": float(fit.pvalues["speed"])} if "speed" in rhs else {})}
json.dump(S, open(OUT / "speed_internal.json", "w"), indent=1)
print(json.dumps(S, indent=1))
