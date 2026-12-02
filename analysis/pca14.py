"""Redundancy of the 14 significant upper-arm rotation features (internal set; Supplementary Figure S3).
Spearman correlation of participant means; eigenvalue shares of the correlation matrix; mean correlation within the left
arm, within the right arm and between arms; the same after removing the group difference (ranks centred within PD and HC).
Output: output/pca14.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json
import numpy as np, pandas as pd

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name

F14 = pd.read_csv(OUT / "forest_armrot14.csv").Feature.tolist()
df, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols) if pooled_feature_name(i, c, j, s) in F14}
t = pd.DataFrame(w).assign(subject=df.subject.values).groupby("subject").mean()[F14]
grp = df.groupby("subject").group.first().reindex(t.index)
L = np.array(["_l_" in f for f in F14])
iu = np.triu_indices(len(F14), 1)


def summary(R):
    lam, V = np.linalg.eigh(R)
    o = lam.argsort()[::-1]; lam, V = np.clip(lam[o], 0, None), V[:, o]
    blk = lambda a, b: float(R[iu][(np.outer(a, b) | np.outer(b, a))[iu]].mean())
    pc2 = V[:, 1] * np.sign(V[L, 1].mean())
    return {"pc_shares_top3": (lam[:3] / lam.sum()).round(3).tolist(),
            "r_left_left": round(blk(L, L), 2), "r_right_right": round(blk(~L, ~L), 2), "r_left_right": round(blk(L, ~L), 2),
            "pc2_splits_sides": bool((pc2[L] > 0).all() and (pc2[~L] < 0).all())}, lam


R = t.corr(method="spearman").to_numpy()
S, lam = summary(R)
Rc = t.rank().groupby(grp.values).transform(lambda x: x - x.mean()).corr().to_numpy()
Sc, _ = summary(Rc)
res = {"n_subjects": int(len(t)), "n_left": int(L.sum()), "n_right": int((~L).sum()), "pooled": S, "group_centred": Sc}
json.dump(res, open(OUT / "pca14.json", "w"), indent=1)
print(json.dumps(res, indent=1))
