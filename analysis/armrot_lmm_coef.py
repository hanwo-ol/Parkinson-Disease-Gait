"""Full mixed-model coefficient table for mean upper-arm rotation, left and right (internal set; Supplementary Table S2).
Primary model (feature ~ group + age + C(sex) + C(leading_side) + (1 | subject), REML); every fixed effect with 95% CI
and P, variance components and intraclass correlation.
Outputs: output/table2_lmm_coef.csv, output/table2_lmm_coef.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys, warnings
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
from pooled_wide import build_pooled_wide_df
from stride_capped_common import lmm_group_test

p, _ = build_pooled_wide_df()
rows, S = [], {}
for f in ["arm_rot_l_mean", "arm_rot_r_mean"]:
    cov = ["age", "sex", "leading_side"]
    sub = p[["subject", "target_binary", f] + cov].dropna()
    terms = ["target_binary"] + [f"C({c})" if sub[c].dtype == object else c for c in cov]
    res = smf.mixedlm(f"{f} ~ {' + '.join(terms)}", sub, groups=sub["subject"]).fit(reml=True)
    ci = res.conf_int()
    for term in res.fe_params.index:
        rows.append({"Feature": f, "Term": term, "Estimate": res.fe_params[term], "CI_low": ci.loc[term, 0],
                     "CI_high": ci.loc[term, 1], "p": res.pvalues[term]})
    var_u, var_e = float(res.cov_re.iloc[0, 0]), float(res.scale)
    chk = lmm_group_test(p, f, predictor="target_binary", covariates=cov)
    S[f] = {"n_obs": int(len(sub)), "n_subjects": int(sub.subject.nunique()),
            "n_PD": int(sub.groupby("subject").target_binary.first().sum()),
            "var_between_subject": var_u, "var_within_subject": var_e, "ICC": var_u / (var_u + var_e),
            "converged": bool(res.converged), "matches_primary": bool(abs(chk["coef"] - res.fe_params["target_binary"]) < 1e-8),
            "levels": {c: sorted(sub[c].astype(str).unique().tolist()) for c in ["sex", "leading_side"]}}
t = pd.DataFrame(rows)
t.to_csv(OUT / "table2_lmm_coef.csv", index=False)
(OUT / "table2_lmm_coef.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False)); print(json.dumps(S, indent=1))
