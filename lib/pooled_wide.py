"""Stride-level table of the 896 pooled features (leading-leg value, otherwise the opposite-leg value of the same
physical side) with group, age, sex and leading side. The set is the one stride_capped_common.FEATURES_CSV points to."""
import pandas as pd

from stride_capped_common import load_stride_capped
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name


def build_pooled_wide_df():
    df, valid_cols = load_stride_capped()
    data = {c: df[c] for c in ("subject", "target_binary", "age", "sex", "leading_side")}
    names = []
    for ipsi_col, contra_col, joint, side in find_ipsi_contra_pairs(valid_cols):
        name = pooled_feature_name(ipsi_col, contra_col, joint, side)
        data[name] = df[ipsi_col].fillna(df[contra_col])
        names.append(name)
    return pd.DataFrame(data), names
