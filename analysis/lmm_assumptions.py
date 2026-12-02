"""Assumption checks for the group mixed models (Methods, Primary analysis; Supplementary Table S2).
For the 42 significant features, the primary model is refitted in the internal and the external set:
  - check of beta_group against effect_rank.csv (internal)
  - residual normality: skewness, excess kurtosis, Shapiro-Wilk on conditional residuals
  - random-intercept normality: Shapiro-Wilk on the predicted participant intercepts
  - residual SD ratio PD / HC
  - ordinary least squares with participant-clustered robust standard errors: P of the group term
Also, for the participant-level model of upper-arm rotation (mean of both arms ~ group + age + sex): residual normality,
Breusch-Pagan test and HC3 robust P. Aggregates only.
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import sys, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name

ref = pd.read_csv(OUT / "effect_rank.csv")
sig = ref.loc[ref.FDR_Q_pooled < 0.05, ["Feature", "LMM_coef_group_pooled", "P_value_pooled"]].set_index("Feature")
assert len(sig) == 42, len(sig)

rows = []
for name, (fc, cc) in {"internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV), "external": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    df, cols = load_feature_clinical_pair(fc, cc)
    assert "leading_side" in df.columns
    pairs = {pooled_feature_name(i, c, j, s): (i, c) for i, c, j, s in find_ipsi_contra_pairs(cols)}
    for feat in sig.index:
        i, c = pairs[feat]
        sub = pd.DataFrame({"value": df[i].fillna(df[c]), "target_binary": df.target_binary, "age": df.age,
                            "sex": df.sex, "leading_side": df.leading_side, "subject": df.subject}).dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = smf.mixedlm("value ~ target_binary + age + C(sex) + C(leading_side)", sub, groups=sub.subject).fit(reml=True)
            ols = smf.ols("value ~ target_binary + age + C(sex) + C(leading_side)", sub).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.subject)[0]})
        r = np.asarray(res.resid)
        re = np.array([v.iloc[0] for v in res.random_effects.values()])
        g = sub.target_binary.to_numpy()
        rows.append({
            "set": name, "feature": feat, "n_obs": len(sub), "beta": res.params["target_binary"],
            "p": res.pvalues["target_binary"], "z": res.tvalues["target_binary"],
            "beta_ref": sig.loc[feat, "LMM_coef_group_pooled"] if name == "internal" else np.nan,
            "skew": stats.skew(r), "exkurt": stats.kurtosis(r), "sw_p_resid": stats.shapiro(r).pvalue,
            "sw_p_re": stats.shapiro(re).pvalue if len(re) >= 3 else np.nan,
            "sd_ratio_pd_hc": r[g == 1].std(ddof=1) / r[g == 0].std(ddof=1),
            "p_cluster_ols": ols.pvalues["target_binary"],
        })
d = pd.DataFrame(rows)
d.to_csv(OUT / "lmm_assumptions_42.csv", index=False)

def summ(x):
    return {
        "n_models": int(len(x)),
        "max_abs_beta_diff_vs_reported": float(np.nanmax(np.abs(x.beta - x.beta_ref))) if x.beta_ref.notna().any() else None,
        "median_abs_skew": float(np.median(np.abs(x["skew"]))), "n_abs_skew_gt1": int((np.abs(x["skew"]) > 1).sum()),
        "median_exkurt": float(np.median(x.exkurt)), "n_exkurt_gt3": int((x.exkurt > 3).sum()),
        "n_sw_resid_p_lt_05": int((x.sw_p_resid < 0.05).sum()), "n_sw_re_p_lt_05": int((x.sw_p_re < 0.05).sum()),
        "sd_ratio_median": float(np.median(x.sd_ratio_pd_hc)), "sd_ratio_range": [float(x.sd_ratio_pd_hc.min()), float(x.sd_ratio_pd_hc.max())],
        "n_cluster_ols_p_lt_05": int((x.p_cluster_ols < 0.05).sum()),
        "n_lmm_p_lt_05": int((x.p < 0.05).sum()),
    }
S = {k: summ(v) for k, v in d.groupby("set")}
armrot = d[d.feature.isin(["arm_rot_l_mean", "arm_rot_r_mean"])][["set", "feature", "beta", "z", "p", "skew", "exkurt", "sw_p_resid", "sd_ratio_pd_hc", "p_cluster_ols"]]
S["arm_rot_mean_rows"] = armrot.round(4).to_dict(orient="records")

# participant-level base OLS (both-arm mean rotation ~ group + age + sex)
for name, (fc, cc) in {"internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV), "external": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    df, cols = load_feature_clinical_pair(fc, cc)
    pairs = {pooled_feature_name(i, c, j, s): (i, c) for i, c, j, s in find_ipsi_contra_pairs(cols)}
    w = {f: df[pairs[f][0]].fillna(df[pairs[f][1]]) for f in ("arm_rot_l_mean", "arm_rot_r_mean")}
    t = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values, age=df.age.values,
                               male=(df.sex == "M").astype(float).values).groupby("subject").mean()
    t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    m = smf.ols("armrot ~ y + age + male", t).fit()
    bp = het_breuschpagan(m.resid, m.model.exog)
    S[f"base_ols_{name}"] = {"n": int(m.nobs), "beta": float(m.params["y"]), "p": float(m.pvalues["y"]),
                             "p_hc3": float(m.get_robustcov_results("HC3").pvalues[1]),
                             "resid_skew": float(stats.skew(m.resid)), "resid_exkurt": float(stats.kurtosis(m.resid)),
                             "sw_p": float(stats.shapiro(m.resid).pvalue), "breusch_pagan_p": float(bp[1])}
(OUT / "lmm_assumptions_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
