"""Posture and geometry covariates (Results, Sensitivity analyses; Supplementary Table S3).
armrot = participant mean of (arm_rot_l_mean + arm_rot_r_mean) / 2; participant-level OLS armrot ~ group + age + sex,
with one covariate added at a time: height, mean elbow flexion, trunk flexion, trunk rotation, forward position of the
shoulders relative to C7 (virtual markers, pelvis frame). Also: upper-arm rotation computed from the virtual markers as
the outcome, and the internal set without the controls recorded at the external-set site.
Post hoc: mean sagittal range of motion of the upper arm (arm_flex_rom, mean of left and right) added as a covariate and
its Spearman correlation with armrot over all participants; group differences in trunk flexion and in the forward
position of the shoulders (OLS covariate ~ group + age + sex).
Output: output/sens_geom.json (aggregates only)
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

num = lambda s: pd.to_numeric(s, errors="coerce")
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
dot = lambda a, b: (a * b).sum(-1)
FEATS = ["arm_rot_l_mean", "arm_rot_r_mean", "elbow_flex_l_mean", "elbow_flex_r_mean", "lumbar_extension_cycle_mean", "lumbar_rotation_cycle_mean",
         "arm_flex_l_rom", "arm_flex_r_rom"]
STRIDES = pd.concat([pd.read_csv(STRIDE_SERIES_INTERNAL),
                     pd.read_csv(STRIDE_SERIES_EXTERNAL)])
STRIDES = STRIDES[STRIDES.stride_index <= 2]
HEIGHT_FILL = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").height_fill   # external-site controls


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_trc(p):
    L = p.read_text(encoding="latin-1").splitlines()
    names = [n for n in L[3].split("\t") if n][2:]
    d = pd.read_csv(p, sep="\t", skiprows=5, header=None, encoding="latin-1").apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    t = d.iloc[:, 1].to_numpy(float)
    X = d.iloc[:, 2:2 + 3 * len(names)].to_numpy(float).reshape(len(d), len(names), 3)
    return t, {n: X[:, k] for k, n in enumerate(names)}


def marker_rot(M, side):
    """Same definition as the original sign check: epicondyle axis in the trunk frame; + = lateral epicondyle forward = internal."""
    up = unit(M["Neck"] - M["midHip"])
    right = M["RShoulder"] - M["LShoulder"]; right = unit(right - dot(right, up)[:, None] * up)
    fwd = np.cross(up, right)
    S = "r" if side == "r" else "L"
    epi = M[f"{S}_lelbow_study"] - M[f"{S}_melbow_study"]
    out = right if side == "r" else -right
    hum = unit((M[f"{S}_lelbow_study"] + M[f"{S}_melbow_study"]) / 2 - M[f"{S}_shoulder_study"])
    epi = epi - dot(epi, hum)[:, None] * hum
    return np.degrees(np.arctan2(dot(epi, fwd), dot(epi, out)))


def c7_shoulder_ap(M):
    """(mean shoulder marker − C7) on the pelvis forward axis (ASIS/PSIS frame, as in A7), mm; larger = shoulders further forward."""
    p_r = unit(M["r.ASIS_study"] - M["L.ASIS_study"])
    asis = (M["r.ASIS_study"] + M["L.ASIS_study"]) / 2
    p_f = asis - (M["r.PSIS_study"] + M["L.PSIS_study"]) / 2; p_f = unit(p_f - dot(p_f, p_r)[:, None] * p_r)
    sh = (M["r_shoulder_study"] + M["L_shoulder_study"]) / 2
    return dot(sh - M["C7_study"], p_f) * 1000


def marker_table(subjects):
    rec, miss = {}, 0
    for (s, tr), g in STRIDES[STRIDES.subject.isin(subjects)].groupby(["subject", "trial"]):
        p = site_dir(s) / f"{tr}.trc"
        if not p.exists():
            miss += 1; continue
        t, M = read_trc(p)
        ap, mk = c7_shoulder_ap(M), (marker_rot(M, "l") + marker_rot(M, "r")) / 2
        for _, r in g.iterrows():
            w = (t >= r.t_start) & (t <= r.t_end)
            if w.sum() < 10:
                continue
            rec.setdefault(s, {"ap": [], "mk": []})
            rec[s]["ap"].append(np.nanmean(ap[w])); rec[s]["mk"].append(np.nanmean(mk[w]))
    return pd.DataFrame({s: {"C7_shoulder_AP": np.mean(v["ap"]), "mk_rot": np.mean(v["mk"])} for s, v in rec.items()}).T, miss


def ols(d, out, extra=None):
    rhs = "y + age + male" + (f" + {extra}" if extra else "")
    d = d.dropna(subset=[out, "y", "age", "male"] + ([extra] if extra else []))
    f = smf.ols(f"{out} ~ {rhs}", d).fit()
    lo, hi = f.conf_int().loc["y"]
    r = {"n": int(len(d)), "n_pd": int(d.y.sum()), "beta_group": float(f.params["y"]), "ci": [float(lo), float(hi)], "p": float(f.pvalues["y"])}
    if extra:
        r.update({"beta_cov": float(f.params[extra]), "p_cov": float(f.pvalues[extra]),
                  "cov_PD_mean": float(d.loc[d.y == 1, extra].mean()), "cov_HC_mean": float(d.loc[d.y == 0, extra].mean())})
    return r


S = {}
for name, (fc, cc) in {"internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV), "external": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    df, cols = load_feature_clinical_pair(fc, cc)
    w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols)
         if pooled_feature_name(i, c, j, s) in FEATS}
    t = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values, age=df.age.values,
                               male=(df.sex == "M").astype(float).values).groupby("subject").mean()
    t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    t["elbow_flex"] = t[["elbow_flex_l_mean", "elbow_flex_r_mean"]].mean(axis=1)
    t["arm_flex_rom"] = t[["arm_flex_l_rom", "arm_flex_r_rom"]].mean(axis=1)
    t = t.rename(columns={"lumbar_extension_cycle_mean": "lumbar_extension", "lumbar_rotation_cycle_mean": "lumbar_rotation"})
    c = pd.read_csv(cc).drop_duplicates("subject").set_index("subject")
    h = num(c.height_m).where(num(c.height_m).notna() | (c.group != "Control"), HEIGHT_FILL.reindex(c.index))
    t["height"] = h.where(h <= 3, h / 100).reindex(t.index)
    mk, miss = marker_table(set(t.index))
    t = t.join(mk)
    R = {"n_subjects": int(len(t)), "n_with_markers": int(t.C7_shoulder_AP.notna().sum()), "missing_trc_trials": miss,
         "base": ols(t, "armrot")}
    for cov in ("height", "elbow_flex", "lumbar_extension", "lumbar_rotation", "C7_shoulder_AP"):
        R[f"+{cov}"] = ols(t, "armrot", cov)
    R["mk_rot"] = ols(t, "mk_rot")
    R["corr_armrot_mkrot"] = float(t[["armrot", "mk_rot"]].corr().iloc[0, 1])
    # post hoc
    R["+arm_flex_rom"] = ols(t, "armrot", "arm_flex_rom")
    rho, p = stats.spearmanr(t.armrot, t.arm_flex_rom, nan_policy="omit")
    R["spearman_armrot_armflexrom"] = {"rho": float(rho), "p": float(p)}
    R["group_diff"] = {cov: ols(t, cov) for cov in ("lumbar_extension", "C7_shoulder_AP")}
    if name == "internal":
        R["without_JBUH_HC"] = ols(t[~t.index.str.startswith("JBUH")], "armrot")
    S[name] = R
(OUT / "sens_geom.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
