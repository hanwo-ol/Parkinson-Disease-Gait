"""Descriptive results for upper-arm rotation reported in Results (External replication).

1. Participant-level upper-arm rotation (stride mean, averaged over both arms; as in sens_geom.py):
   SD by group, share of patients above the HC median and above the highest HC value, both sets.
2. External set: mixed model of upper-arm rotation range of motion (left, right) with 95% CI,
   same model as the internal 896 features.
3. External set: replication status of the trunk rotation features among the 42 (from sig42_cards.csv).
Output: output/armrot_descriptive.json (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from stride_capped_common import load_feature_clinical_pair
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name, COVARIATES_FORMULA

FEATS = ["arm_rot_l_mean", "arm_rot_r_mean", "arm_rot_l_rom", "arm_rot_r_rom"]


def pooled(fc, cc):
    df, cols = load_feature_clinical_pair(fc, cc)
    w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols)
         if pooled_feature_name(i, c, j, s) in FEATS}
    return pd.DataFrame(w).assign(subject=df.subject.values, target_binary=df.target_binary.values,
                                  age=df.age.values, sex=df.sex.values, leading_side=df.leading_side.values)


def lmm(d, feat):
    sub = d.rename(columns={feat: "value"})[["value", "target_binary", "age", "sex", "leading_side", "subject"]].dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm(f"value ~ {COVARIATES_FORMULA}", sub, groups=sub["subject"]).fit(reml=True)
    lo, hi = res.conf_int().loc["target_binary"]
    return {"beta": float(res.params["target_binary"]), "ci": [float(lo), float(hi)],
            "p": float(res.pvalues["target_binary"]), "n_subjects": int(sub.subject.nunique())}


R = {}
for name, (fc, cc) in {"internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV),
                       "external": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    d = pooled(fc, cc)
    t = d.groupby("subject")[["arm_rot_l_mean", "arm_rot_r_mean", "target_binary"]].mean()
    t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    pdv, hcv = t.loc[t.target_binary == 1, "armrot"], t.loc[t.target_binary == 0, "armrot"]
    r = {"n_pd": int(len(pdv)), "n_hc": int(len(hcv)),
         "sd_pd": float(pdv.std(ddof=1)), "sd_hc": float(hcv.std(ddof=1)),
         "pct_pd_above_hc_median": float((pdv > hcv.median()).mean() * 100),
         "pct_pd_above_hc_max": float((pdv > hcv.max()).mean() * 100)}
    if name == "external":
        r["rom_lmm"] = {f: lmm(d, f) for f in ("arm_rot_l_rom", "arm_rot_r_rom")}
        r["mean_lmm_check"] = {f: lmm(d, f) for f in ("arm_rot_l_mean", "arm_rot_r_mean")}
    R[name] = r

card = pd.read_csv(OUT / "sig42_cards.csv")
tr = card[card.Feature.str.startswith("lumbar_rotation")]
R["external"]["trunk_rotation"] = {"n": int(len(tr)), "n_replicated": int(tr.replicated.sum()),
                                   "ext_q": sorted(round(float(q), 3) for q in tr.ext_q),
                                   "n_opposite_sign": int((~tr.same_sign.astype(bool)).sum())}

(OUT / "armrot_descriptive.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))
