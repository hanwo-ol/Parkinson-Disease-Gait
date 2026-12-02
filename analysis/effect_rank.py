"""Effect sizes of the 896 pooled features (internal set).
d = beta_group / SD, SD = standard deviation of the feature across all strides; rank by |d| and by P; per joint angle the
largest |d| (Figure 2b) and the number of independent signals among the 42 significant features (participant-mean
Spearman |rho| >= 0.7 counted as one signal).
Outputs: output/effect_rank.csv, output/effect_rank.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name

pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv").set_index("Feature")
df, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
pooled = {}
for ipsi, contra, joint, side in find_ipsi_contra_pairs(cols):
    nm = pooled_feature_name(ipsi, contra, joint, side)
    if nm in pl.index:
        pooled[nm] = df[ipsi].fillna(df[contra])
P = pd.DataFrame(pooled)
P["subject"] = df.subject.values
sd = P.drop(columns="subject").std()
t = pl[["Joint", "LMM_coef_group_pooled", "P_value_pooled", "FDR_Q_pooled"]].copy()
t["sd"] = sd.reindex(t.index)
t["d"] = t.LMM_coef_group_pooled / t.sd
t["abs_d"] = t.d.abs()
t["rank_d"] = t.abs_d.rank(ascending=False, method="min").astype(int)
t["rank_p"] = t.P_value_pooled.rank(method="min").astype(int)
t = t.sort_values("rank_d")
t.to_csv(OUT / "effect_rank.csv")

top20 = t.head(20)
S = {"n_features": int(len(t)), "n_missing_sd": int(t.sd.isna().sum()),
     "top20_by_abs_d": [[f, r.Joint, round(r.d, 2), float(f"{r.P_value_pooled:.2g}")] for f, r in top20.iterrows()],
     "top10_by_p": [[f, t.loc[f, "Joint"], round(t.loc[f, "d"], 2), float(f"{t.loc[f, 'P_value_pooled']:.2g}")]
                    for f in t.sort_values("rank_p").head(10).index],
     "best_rank_d_by_joint": t.groupby("Joint").rank_d.min().sort_values().head(12).to_dict(),
     "max_abs_d_by_joint": t.groupby("Joint").abs_d.max().sort_values(ascending=False).head(12).round(2).to_dict()}

# independent signals among the 42: features with participant-mean Spearman |rho| >= 0.7 count as one signal
sig = t[t.FDR_Q_pooled < 0.05].index.tolist()
subj = P.groupby("subject")[sig].mean()
rho = subj.corr(method="spearman").abs().fillna(0).to_numpy().copy()
np.fill_diagonal(rho, 1)
cl = fcluster(linkage(squareform(1 - rho, checks=False), "average"), t=0.3, criterion="distance")
cdf = pd.DataFrame({"Feature": sig, "Joint": t.loc[sig, "Joint"].values, "cluster": cl})
S["n_sig"] = len(sig)
S["n_signals_total"] = int(cdf.cluster.nunique())
S["signals_by_joint"] = cdf.groupby("Joint").cluster.nunique().sort_values(ascending=False).to_dict()
S["features_by_joint"] = cdf.groupby("Joint").size().sort_values(ascending=False).to_dict()
(OUT / "effect_rank.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1))
