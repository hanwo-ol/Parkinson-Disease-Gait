"""Sensitivity analysis: the 42 significant features refitted without age.

value ~ group + C(sex) + C(leading_side), random intercept per participant, REML (internal set).
Reports how many of the 42 group coefficients keep their sign.
Output: output/age_sensitivity.csv, output/age_sensitivity.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from stride_capped_common import load_stride_capped
from sig_features import significant_features

sig = significant_features().set_index("Feature")
df, _ = load_stride_capped()
rows = []
for f, r in sig.iterrows():
    sub = pd.DataFrame({"value": df[r.Ipsi_col].fillna(df[r.Contra_col]), "target_binary": df.target_binary,
                        "sex": df.sex, "leading_side": df.leading_side, "subject": df.subject}).dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm("value ~ target_binary + C(sex) + C(leading_side)", sub, groups=sub["subject"]).fit(reml=True)
    b = float(res.params["target_binary"])
    rows.append({"Feature": f, "beta_with_age": float(r.LMM_coef_group_pooled), "beta_without_age": b,
                 "same_sign": bool(np.sign(b) == np.sign(r.LMM_coef_group_pooled))})
T = pd.DataFrame(rows)
T.to_csv(OUT / "age_sensitivity.csv", index=False)
S = {"n": int(len(T)), "n_same_sign": int(T.same_sign.sum())}
(OUT / "age_sensitivity.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(S)
