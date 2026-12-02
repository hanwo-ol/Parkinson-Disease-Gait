"""Sensitivity analyses of the upper-arm rotation difference (Results, Sensitivity analyses).
A. Strides with |angle| > 90 deg (rule of the curve figures) by group, external-site recordings
B. External set: gait speed (pelvis displacement / stride duration, from the .mot files) by group (Welch t test), and
   armrot ~ group + age + sex (+ speed), participant-level OLS
C. Other components of a flexed posture: trunk flexion and elbow flexion from the primary model; correlation of armrot
   with trunk flexion in patients
D. More affected upper limb (internal-set patients): HC-median-subtracted rotation of the more vs the less affected arm,
   Wilcoxon signed-rank test, median paired difference with participant bootstrap 95% CI (B = 2,000, seed 0)
E. Internal-set patients at H&Y <= 2 vs controls: armrot ~ group + age + sex, participant-level OLS
armrot = participant mean of (arm_rot_l_mean + arm_rot_r_mean) / 2. Output: output/quick_checks.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name
S = {}


def subj_table(feat, clin, keep):
    df, cols = load_feature_clinical_pair(feat, clin)
    w = {}
    for ipsi, contra, joint, side in find_ipsi_contra_pairs(cols):
        nm = pooled_feature_name(ipsi, contra, joint, side)
        if nm in keep:
            w[nm] = df[ipsi].fillna(df[contra])
    t = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values, age=df.age.values,
                               male=(df.sex == "M").astype(float).values).groupby("subject").mean()
    t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    return t


KEEP = ["arm_rot_l_mean", "arm_rot_r_mean", "lumbar_extension_cycle_mean"]
ti = subj_table(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, KEEP)
te = subj_table(VAL_FEATURES_CSV, VAL_CLINICAL_CSV, KEEP)
clin_all = pd.concat([pd.read_csv(TRAIN_CLINICAL_CSV), pd.read_csv(VAL_CLINICAL_CSV)]).drop_duplicates("subject").set_index("subject")

# ---------------------------------------------------------------- A, B: strides of the external-site recordings
st = pd.concat([pd.read_csv(STRIDE_SERIES_INTERNAL),
                pd.read_csv(STRIDE_SERIES_EXTERNAL)])
st = st[st.subject.str.startswith("JBUH") & (st.stride_index <= 2) & st.subject.isin(set(ti.index) | set(te.index))]


def read_mot(p):
    lines = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


excl = {g: {"strides": 0, "excl_rot": 0, "excl_flex": 0} for g in ("Parkinson", "Control")}
spd = {}
for (s, tr), g in st.groupby(["subject", "trial"]):
    p = MOTION_ROOT / "JBUH" / s / f"{tr}.mot"
    if not p.exists() or s not in clin_all.index:
        continue
    m = read_mot(p); grp = clin_all.group[s]
    for _, r in g.iterrows():
        w = m[(m.time >= r.t_start) & (m.time <= r.t_end)]
        if len(w) < 10:
            continue
        excl[grp]["strides"] += 1
        for c, k in (("arm_rot", "excl_rot"), ("arm_flex", "excl_flex")):
            if any(np.abs((w[f"{c}_{sd}"].to_numpy() + 180) % 360 - 180).max() > 90 for sd in "lr"):
                excl[grp][k] += 1
        d = np.hypot(w.pelvis_tx.iloc[-1] - w.pelvis_tx.iloc[0], w.pelvis_tz.iloc[-1] - w.pelvis_tz.iloc[0])
        spd.setdefault(s, []).append(d / (r.t_end - r.t_start))
S["A_exclusion"] = excl
speed = pd.Series({k: float(np.mean(v)) for k, v in spd.items()}, name="speed")
e = te.join(speed, how="inner")
S["B_speed"] = {"n": int(len(e)), "n_pd": int(e.y.sum()),
                "speed_PD": float(e[e.y == 1].speed.mean()), "speed_HC": float(e[e.y == 0].speed.mean()),
                "speed_p_welch": float(stats.ttest_ind(e[e.y == 1].speed, e[e.y == 0].speed, equal_var=False).pvalue)}
for lab, f in (("no_speed", "armrot ~ y + age + male"), ("with_speed", "armrot ~ y + age + male + speed")):
    fit = smf.ols(f, e).fit()
    lo, hi = fit.conf_int().loc["y"]
    S["B_speed"][lab] = {"beta_group": float(fit.params["y"]), "ci": [float(lo), float(hi)], "p": float(fit.pvalues["y"]),
                         **({"beta_speed": float(fit.params["speed"]), "p_speed": float(fit.pvalues["speed"])} if "speed" in f else {})}

# ---------------------------------------------------------------- C. other components of a flexed posture
pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv").set_index("Feature")
S["C_posture"] = {f: {"beta_group": float(pl.loc[f, "LMM_coef_group_pooled"]), "p": float(pl.loc[f, "P_value_pooled"]),
                      "q": float(pl.loc[f, "FDR_Q_pooled"])}
                  for f in ["lumbar_extension_cycle_mean", "elbow_flex_l_mean", "elbow_flex_r_mean", "arm_rot_l_mean", "arm_rot_r_mean"]}
pdi = ti[ti.y == 1]
r = stats.spearmanr(pdi.armrot, pdi.lumbar_extension_cycle_mean)
S["C_posture"]["PD_corr_armrot_lumbar_ext"] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(pdi))}

# ---------------------------------------------------------------- D. more affected upper limb
side = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").more_affected_side.reindex(ti.index)
hc = ti[ti.y == 0]
off_l = ti.arm_rot_l_mean - hc.arm_rot_l_mean.median(); off_r = ti.arm_rot_r_mean - hc.arm_rot_r_mean.median()
d = pd.DataFrame({"side": side, "l": off_l, "r": off_r})[ti.y == 1]
d = d[d.side.isin(["L", "R"])]
aff = np.where(d.side == "L", d.l, d.r); un = np.where(d.side == "L", d.r, d.l)
S["D_clinical_side"] = {"n": int(len(d)), "n_L": int((d.side == "L").sum()), "n_R": int((d.side == "R").sum()),
                        "affected_median": float(np.median(aff)), "less_affected_median": float(np.median(un)),
                        "p_wilcoxon": float(stats.wilcoxon(aff, un).pvalue),
                        "median_paired_diff": float(np.median(aff - un)),
                        "median_paired_diff_ci": [float(v) for v in np.percentile(
                            [np.median((aff - un)[i]) for i in np.random.default_rng(0).integers(0, len(aff), (2000, len(aff)))],
                            [2.5, 97.5])],
                        "n_same_or_missing": int((ti.y == 1).sum() - len(d))}

# ---------------------------------------------------------------- E. patients at H&Y <= 2
# H&Y values outside 1-5 treated as missing
hy = pd.to_numeric(clin_all.HY_stage, errors="coerce").reindex(ti.index).where(lambda v: v.between(1, 5))
early = ti[(ti.y == 0) | ((ti.y == 1) & (hy <= 2))]
fit = smf.ols("armrot ~ y + age + male", early).fit(); lo, hi = fit.conf_int().loc["y"]
S["E_early"] = {"n_pd_hy_le2": int(((early.y == 1)).sum()), "n_hc": int((early.y == 0).sum()),
                "hy_counts_PD": hy[ti.y == 1].value_counts().sort_index().to_dict(),
                "beta_group": float(fit.params["y"]), "ci": [float(lo), float(hi)], "p": float(fit.pvalues["y"])}
S["E_early"]["hy_counts_PD"] = {str(k): int(v) for k, v in S["E_early"]["hy_counts_PD"].items()}

(OUT / "quick_checks.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1))
