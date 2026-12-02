"""Group coefficients with 95% CI of the 14 significant upper-arm rotation features in both sets (Figure 5a).

Same model as the primary analysis, fitted in the internal and in the external set:
value ~ group + age + C(sex) + C(leading_side), random intercept per participant, REML.
Coefficients are checked against pooled_feature_lmm_fdr.csv (internal) and sig42_cards.csv (external).
Output: output/forest_armrot14.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import stride_capped_common as scc
from pooled_wide import build_pooled_wide_df

warnings.filterwarnings("ignore")
pi, _ = build_pooled_wide_df()                       # internal set
scc.FEATURES_CSV, scc.CLINICAL_CSV = VAL_FEATURES_CSV, VAL_CLINICAL_CSV
pe, _ = build_pooled_wide_df()                       # external set
card = pd.read_csv(OUT / "sig42_cards.csv").set_index("Feature")
AR = [f for f in card.index if f.startswith("arm_rot")]


def fit_ci(df, f):
    cov = ["age", "sex", "leading_side"]
    sub = df[["subject", "target_binary", f] + cov].dropna()
    terms = ["target_binary"] + [f"C({c})" if sub[c].dtype == object else c for c in cov]
    r = smf.mixedlm(f"{f} ~ {' + '.join(terms)}", sub, groups=sub["subject"]).fit(reml=True)
    lo, hi = r.conf_int().loc["target_binary"]
    return r.fe_params["target_binary"], lo, hi


rows = []
for f in AR:
    bi, be = fit_ci(pi, f), fit_ci(pe, f)
    rows.append({"Feature": f, "int_b": bi[0], "int_lo": bi[1], "int_hi": bi[2], "ext_b": be[0], "ext_lo": be[1], "ext_hi": be[2],
                 "int_q": card.loc[f, "FDR_Q_pooled"], "ext_q": card.loc[f, "ext_q"], "replicated": bool(card.loc[f, "replicated"])})
fr = pd.DataFrame(rows)
fr["side"] = fr.Feature.str[8]
fr = fr.sort_values(["side", "int_b"], ascending=[True, False]).reset_index(drop=True)
assert np.allclose(fr.set_index("Feature").int_b, card.loc[fr.Feature, "LMM_coef_group_pooled"], atol=1e-6)
assert np.allclose(fr.set_index("Feature").ext_b, card.loc[fr.Feature, "ext_coef"], atol=1e-6)
fr.to_csv(OUT / "forest_armrot14.csv", index=False)
print(fr.round(3).to_string(index=False))
