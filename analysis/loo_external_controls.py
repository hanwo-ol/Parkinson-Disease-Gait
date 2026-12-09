"""External controls left out one at a time (post hoc; Methods, Supplementary Table S3 note).
The mixed model of the feature screen for arm_rot_l_mean and arm_rot_r_mean in the external set, refitted once without
each external control (patients unchanged). Reports the full-sample estimate, the range of the group coefficient and
the largest P value.
Output: output/loo_external_controls.json (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, warnings
import pandas as pd
import statsmodels.formula.api as smf

from stride_capped_common import load_feature_clinical_pair, find_ipsi_contra_pairs, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from pooled_feature_lmm_fdr import pooled_feature_name, COVARIATES_FORMULA

FEATS = ["arm_rot_l_mean", "arm_rot_r_mean"]


def lmm(d, feat):
    sub = d.rename(columns={feat: "value"})[["value", "target_binary", "age", "sex", "leading_side", "subject"]].dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm(f"value ~ {COVARIATES_FORMULA}", sub, groups=sub["subject"]).fit(reml=True)
    lo, hi = res.conf_int().loc["target_binary"]
    return {"beta": float(res.params["target_binary"]), "ci": [float(lo), float(hi)], "p": float(res.pvalues["target_binary"])}


df, cols = load_feature_clinical_pair(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)
w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols)
     if pooled_feature_name(i, c, j, s) in FEATS}
d = pd.DataFrame(w).assign(subject=df.subject.values, target_binary=df.target_binary.values, age=df.age.values,
                           sex=df.sex.values, leading_side=df.leading_side.values)
hc = sorted(d.loc[d.target_binary == 0, "subject"].unique())
out = {"n_pd": int(d.loc[d.target_binary == 1, "subject"].nunique()), "n_hc": len(hc)}
for f in FEATS:
    loo = [lmm(d[d.subject != s], f) for s in hc]
    out[f] = {"full": lmm(d, f), "beta_min": min(r["beta"] for r in loo), "beta_max": max(r["beta"] for r in loo),
              "p_max": max(r["p"] for r in loo)}
(OUT / "loo_external_controls.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
