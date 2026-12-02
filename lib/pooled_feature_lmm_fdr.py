"""Primary analysis: one linear mixed model per pooled feature (896), Benjamini-Hochberg FDR over all 896.

A pooled feature takes, in each stride, the value computed from the leading-leg stride or, if that is absent, from the
opposite leg's own cycle (stride_capped_common.find_ipsi_contra_pairs); leading side enters the model as a covariate.
    value ~ group + age + C(sex) + C(leading_side), random intercept per participant, REML; Wald z test for group.
Output: output/pooled_feature_lmm_fdr.csv (one row per pooled feature), output/pooled_run_summary.txt
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from stride_capped_common import OUTPUT_DIR, assign_channel, load_stride_capped
from stride_capped_common import find_ipsi_contra_pairs

COVARIATES_FORMULA = "target_binary + age + C(sex) + C(leading_side)"


def pooled_feature_name(ipsi_col, contra_col, joint, side):
    """Column name without the leading-leg / opposite-leg tag."""
    if side == "midline":
        # e.g. pelvis_tilt_L_cycle_min / pelvis_tilt_R_cycle_min -> pelvis_tilt_cycle_min
        return ipsi_col.replace("_L_cycle_", "_cycle_")
    # e.g. ankle_angle_l_ipsi_time_delay_s -> ankle_angle_l_time_delay_s
    return ipsi_col.replace(f"_{side}_ipsi_", f"_{side}_")


def fit_pooled(df, ipsi_col, contra_col):
    value = df[ipsi_col].fillna(df[contra_col])
    sub = pd.DataFrame({
        "value": value,
        "target_binary": df["target_binary"],
        "age": df["age"],
        "sex": df["sex"],
        "leading_side": df["leading_side"],
        "subject": df["subject"],
    }).dropna()
    if sub["subject"].nunique() < 5 or sub["target_binary"].nunique() < 2:
        return None
    formula = f"value ~ {COVARIATES_FORMULA}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = smf.mixedlm(formula, sub, groups=sub["subject"])
            res = md.fit(reml=True)
    except Exception:
        return None
    if "target_binary" not in res.params.index:
        return None
    return {
        "coef": float(res.params["target_binary"]),
        "p_value": float(res.pvalues["target_binary"]),
        "ci_low": float(res.conf_int().loc["target_binary", 0]),
        "ci_high": float(res.conf_int().loc["target_binary", 1]),
        "z": float(res.tvalues["target_binary"]),
        "age_coef": float(res.params["age"]),
        "age_p": float(res.pvalues["age"]),
        "n_obs": int(sub.shape[0]),
        "n_subjects": int(sub["subject"].nunique()),
        "converged": bool(res.converged),
    }


def main():
    print("Loading stride-level dataset (stride_index<=2, no averaging)...")
    df, valid_cols = load_stride_capped()
    pairs = find_ipsi_contra_pairs(valid_cols)
    print(f"Found {len(pairs)} ipsi/contra (or L/R_cycle) column pairs -> {len(pairs)} pooled features "
          f"(was {len(valid_cols)} split features)")

    rows = []
    for i, (ipsi_col, contra_col, joint, side) in enumerate(pairs):
        pooled_name = pooled_feature_name(ipsi_col, contra_col, joint, side)
        r = fit_pooled(df, ipsi_col, contra_col)
        if r is None:
            rows.append({
                "Feature": pooled_name, "Joint": joint, "Side": side,
                "Ipsi_col": ipsi_col, "Contra_col": contra_col,
                "Channel": assign_channel(ipsi_col),
                "LMM_coef_group_pooled": np.nan, "P_value_pooled": 1.0,
                "CI_low": np.nan, "CI_high": np.nan, "z": np.nan, "Age_coef": np.nan, "Age_p": np.nan,
                "N_obs_pooled": 0, "N_subjects_pooled": 0, "Converged_pooled": False,
            })
        else:
            rows.append({
                "Feature": pooled_name, "Joint": joint, "Side": side,
                "Ipsi_col": ipsi_col, "Contra_col": contra_col,
                "Channel": assign_channel(ipsi_col),
                "LMM_coef_group_pooled": r["coef"], "P_value_pooled": r["p_value"],
                "CI_low": r["ci_low"], "CI_high": r["ci_high"], "z": r["z"],
                "Age_coef": r["age_coef"], "Age_p": r["age_p"],
                "N_obs_pooled": r["n_obs"], "N_subjects_pooled": r["n_subjects"],
                "Converged_pooled": r["converged"],
            })
        if (i + 1) % 100 == 0:
            print(f"  ...{i + 1}/{len(pairs)} fitted")

    result = pd.DataFrame(rows)
    p = result["P_value_pooled"].fillna(1.0).to_numpy()
    reject, q, _, _ = multipletests(p, alpha=0.05, method="fdr_bh")
    result["FDR_Q_pooled"] = q
    result["FDR_sig_pooled_Q05"] = reject
    result = result.sort_values(["FDR_sig_pooled_Q05", "FDR_Q_pooled"], ascending=[False, True]).reset_index(drop=True)

    out_path = OUTPUT_DIR / "pooled_feature_lmm_fdr.csv"
    result.to_csv(out_path, index=False)

    n_conv = int(result["Converged_pooled"].sum())
    n_sig = int(result["FDR_sig_pooled_Q05"].sum())
    with open(OUTPUT_DIR / "pooled_run_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"N pooled features: {len(result)} (was {len(valid_cols)} split features)\n")
        f.write(f"Converged: {n_conv}/{len(result)}\n")
        f.write(f"FDR<0.05 (pooled, group+age+sex+leading_side): {n_sig}/{len(result)}\n\n")

        f.write("=== Per-joint significant count ===\n")
        joint_summary = result.groupby("Joint").agg(
            N_features=("Feature", "count"),
            N_significant=("FDR_sig_pooled_Q05", "sum"),
        ).reset_index()
        joint_summary["Pct_significant"] = (joint_summary["N_significant"] / joint_summary["N_features"] * 100).round(1)
        joint_summary = joint_summary.sort_values("N_significant", ascending=False)
        f.write(joint_summary.to_string(index=False) + "\n\n")

        f.write("=== All significant pooled features ===\n")
        sig = result[result["FDR_sig_pooled_Q05"]]
        f.write(sig[["Feature", "Joint", "Side", "LMM_coef_group_pooled", "P_value_pooled",
                      "FDR_Q_pooled", "N_obs_pooled"]].to_string(index=False) + "\n\n")

    print(f"Saved: {out_path}")
    print(f"Saved: {OUTPUT_DIR / 'pooled_run_summary.txt'}")


if __name__ == "__main__":
    main()
