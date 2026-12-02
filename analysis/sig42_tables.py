"""The 42 significant features of the internal set (Table 2 and the full-model supplementary table).
Primary model; group coefficients are checked against pooled_feature_lmm_fdr.csv before anything is written.
PD and HC columns: mean (SD) of participant means. |d| = |beta_group| / SD of the feature across all strides.
Outputs: output/table2_sig42.csv, output/supp_table_sig42_full.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

from stride_capped_common import load_stride_capped

pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv")
sig = pl[pl.FDR_sig_pooled_Q05].set_index("Feature")
assert len(sig) == 42
ref = pd.read_csv(OUT / "effect_rank.csv").set_index("Feature")

df, _ = load_stride_capped()
assert len(df) == 207

rows, full = [], []
for f, r in sig.iterrows():
    v = df[r.Ipsi_col].fillna(df[r.Contra_col])
    sub = pd.DataFrame({"value": v, "group": df.target_binary, "age": df.age, "sex": df.sex,
                        "lead": df.leading_side, "subject": df.subject}).dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm("value ~ group + age + C(sex, Treatment('F')) + C(lead, Treatment('L'))",
                          sub, groups=sub.subject).fit(reml=True)
    b = res.params["group"]
    assert np.isclose(b, r.LMM_coef_group_pooled, rtol=1e-6), (f, b, r.LMM_coef_group_pooled)
    ci = res.conf_int()
    sd = sub.value.std(ddof=1)
    assert np.isclose(abs(b) / sd, ref.loc[f, "abs_d"], rtol=1e-6), f
    sm = sub.groupby("subject").agg(value=("value", "mean"), group=("group", "first"))
    pd_, hc = sm.value[sm.group == 1], sm.value[sm.group == 0]
    vb, vw = float(res.cov_re.iloc[0, 0]), float(res.scale)
    rows.append({"Feature": f, "Joint": r.Joint, "PD_mean": pd_.mean(), "PD_sd": pd_.std(ddof=1),
                 "HC_mean": hc.mean(), "HC_sd": hc.std(ddof=1), "beta": b, "lo": ci.loc["group", 0],
                 "hi": ci.loc["group", 1], "abs_d": abs(b) / sd, "q": r.FDR_Q_pooled,
                 "n_obs": len(sub), "n_subj": sub.subject.nunique(), "n_pd": len(pd_), "n_hc": len(hc)})
    terms = {"group": "group", "age": "age", "sex": "C(sex, Treatment('F'))[T.M]", "lead": "C(lead, Treatment('L'))[T.R]",
             "intercept": "Intercept"}
    d = {"Feature": f}
    for k, t in terms.items():
        d[f"{k}_b"], d[f"{k}_lo"], d[f"{k}_hi"], d[f"{k}_p"] = res.params[t], ci.loc[t, 0], ci.loc[t, 1], res.pvalues[t]
    d.update({"var_between": vb, "var_within": vw, "icc": vb / (vb + vw), "n_obs": len(sub), "n_subj": sub.subject.nunique()})
    full.append(d)

T = pd.DataFrame(rows); F = pd.DataFrame(full)
T.to_csv(OUT / "table2_sig42.csv", index=False); F.to_csv(OUT / "supp_table_sig42_full.csv", index=False)
print(T[["n_obs", "n_subj", "n_pd", "n_hc"]].drop_duplicates().to_string())
print(F[F.Feature.isin(["arm_rot_l_mean", "arm_rot_r_mean"])].round(2).T.to_string())
