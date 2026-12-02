"""The features that differed significantly between PD and HC in the internal set (FDR q < 0.05 over 896)."""
import pandas as pd
from paths import OUT

Q_THRESHOLD = 0.05


def significant_features():
    """Rows of the 896-feature mixed-model output with q < 0.05 (written by analysis/lmm_896.py)."""
    d = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv")
    return d[d["FDR_Q_pooled"] < Q_THRESHOLD].reset_index(drop=True)
