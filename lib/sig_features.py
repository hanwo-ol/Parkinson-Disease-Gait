import pandas as pd
from paths import OUT

Q_THRESHOLD = 0.05


def significant_features():
    d = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv")
    return d[d["FDR_Q_pooled"] < Q_THRESHOLD].reset_index(drop=True)
