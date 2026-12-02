"""Shared loaders for the analysis sets.

Unit of observation: one stride; up to the first two strides (stride_index <= MAX_STRIDE) of the one trial selected per
participant (pipeline/build_analysis_set.py). The metatarsophalangeal angle (mtp_angle) is not analysed: the pipeline
configuration excludes it, and its traces are constant zero in OpenCap output.

Feature columns come in two versions per physical side: computed from the leading-leg stride (`_ipsi_`, midline `_L_cycle_`)
or from the opposite leg's own cycle (`_contra_`, midline `_R_cycle_`); in each stride only one of the two is present.
find_ipsi_contra_pairs() lists these pairs; a pooled feature takes whichever value is present (pooled_feature_lmm_fdr.py).
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_STRIDE = 2
EXCLUDED_JOINT_PREFIXES = ["mtp_angle"]
JOINT_PREFIXES = [
    "ankle_angle", "arm_add", "arm_flex", "arm_rot", "elbow_flex",
    "hip_adduction", "hip_flexion", "hip_rotation", "knee_angle",
    "pro_sup", "subtalar_angle", "mtp_angle",
    "lumbar_bending", "lumbar_extension", "lumbar_rotation",
    "pelvis_list", "pelvis_rotation", "pelvis_tilt",
]
JOINT_PREFIXES_SORTED = sorted(JOINT_PREFIXES, key=len, reverse=True)
# pelvis and trunk angles are single channels: their _L_/_R_ token marks the leg whose cycle defines the window
MIDLINE_JOINTS = {"lumbar_bending", "lumbar_extension", "lumbar_rotation", "pelvis_list", "pelvis_rotation", "pelvis_tilt"}
META_COLS = ["subject", "trial", "group", "stride_index", "Prog", "leading_side", "trial_selection_tier"]


def assign_joint(feature_name):
    """Joint type of a feature column (left and right together)."""
    for prefix in JOINT_PREFIXES_SORTED:
        if feature_name.startswith(prefix):
            return prefix
    return "other"


def assign_channel(feature_name):
    """One of the 28 joint-angle channels (left and right separate for bilateral joints)."""
    for prefix in JOINT_PREFIXES_SORTED:
        if feature_name.startswith(prefix):
            if prefix in MIDLINE_JOINTS:
                return prefix
            rest = feature_name[len(prefix):]
            side = rest[1:2] if len(rest) > 1 and rest[0] == "_" else ""
            return f"{prefix}_{side}" if side in ("l", "r") else prefix
    return "other"


def load_feature_clinical_pair(features_csv, clinical_csv):
    """Strides (stride_index <= MAX_STRIDE) of one analysis set joined to group, age and sex; returns (df, feature columns)."""
    df_feat = pd.read_csv(features_csv).replace([np.inf, -np.inf], np.nan)
    df_feat = df_feat[df_feat["stride_index"] <= MAX_STRIDE].copy()
    df_clin = pd.read_csv(clinical_csv)
    feature_cols = [c for c in df_feat.columns if c not in META_COLS and not c.startswith(tuple(EXCLUDED_JOINT_PREFIXES))]
    df = df_feat.merge(df_clin[["subject", "group", "age", "sex"]], on="subject", how="inner").copy()
    df["target_binary"] = df["group"].apply(lambda x: 1 if "Parkinson" in str(x) else 0)
    return df, feature_cols


def load_stride_capped():
    """Strides of the set that FEATURES_CSV / CLINICAL_CSV point to (internal set by default); returns (df, non-empty feature columns)."""
    df_feat = pd.read_csv(FEATURES_CSV).replace([np.inf, -np.inf], np.nan)
    df_feat = df_feat[df_feat["stride_index"] <= MAX_STRIDE].copy()
    df_clin = pd.read_csv(CLINICAL_CSV)
    feature_cols = [c for c in df_feat.columns if c not in META_COLS and not c.startswith(tuple(EXCLUDED_JOINT_PREFIXES))]
    df = df_feat.merge(df_clin[["subject", "group", "UPDRS", "age", "sex", "height_m", "weight_kg"]],
                       on="subject", how="inner").copy()
    df["target_binary"] = df["group"].apply(lambda x: 1 if "Parkinson" in str(x) else 0)
    valid_cols = df[feature_cols].columns[df[feature_cols].notna().any()].tolist()
    return df, valid_cols


def find_ipsi_contra_pairs(valid_cols):
    """(leading-leg column, opposite-leg column, joint, side) for every feature present in both versions."""
    pairs = []
    for col in valid_cols:
        m = re.match(r"^(.+?)_(l|r)_ipsi_(.+)$", col)
        if m:
            prefix, side, suffix = m.groups()
            contra_col = f"{prefix}_{side}_contra_{suffix}"
            if contra_col in valid_cols:
                pairs.append((col, contra_col, prefix, side))
            continue
        m2 = re.match(r"^(.+?)_L_cycle_(.+)$", col)
        if m2:
            prefix, suffix = m2.groups()
            r_col = f"{prefix}_R_cycle_{suffix}"
            if r_col in valid_cols:
                pairs.append((col, r_col, prefix, "midline"))
    return pairs


def lmm_group_test(df, feature, predictor="target_binary", covariates=None, subset=None):
    """Linear mixed model feature ~ predictor + covariates + (1 | subject), REML; None if it cannot be fitted."""
    covariates = covariates or []
    data = df if subset is None else df[subset]
    sub = data[["subject", predictor, feature] + covariates].dropna()
    if sub[predictor].nunique() < 2 or sub["subject"].nunique() < 5:
        return None
    terms = [predictor] + [f"C({c})" if sub[c].dtype == object else c for c in covariates]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = smf.mixedlm(f"{feature} ~ {' + '.join(terms)}", sub, groups=sub["subject"]).fit(reml=True)
        if predictor not in res.params.index:
            return None
        return {"coef": float(res.params[predictor]), "p_value": float(res.pvalues[predictor]),
                "converged": bool(res.converged), "n_obs": int(sub.shape[0]), "n_subjects": int(sub["subject"].nunique())}
    except Exception:
        return None
