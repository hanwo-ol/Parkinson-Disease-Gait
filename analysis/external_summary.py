import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *
import json
import warnings
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
import stride_capped_common as scc
from stride_capped_common import lmm_group_test
from pooled_wide import build_pooled_wide_df
from sig_features import significant_features

warnings.filterwarnings("ignore")
sig = significant_features()
SIG = sig.Feature.tolist()

pooled_i, _ = build_pooled_wide_df()
scc.FEATURES_CSV, scc.CLINICAL_CSV = VAL_FEATURES_CSV, VAL_CLINICAL_CSV
pooled_e, _ = build_pooled_wide_df()

ext = []
for f in SIG:
    r = lmm_group_test(pooled_e, f, predictor="target_binary", covariates=["age", "sex", "leading_side"])
    ext.append({"Feature": f, "ext_coef": r["coef"] if r else np.nan, "ext_p": r["p_value"] if r else np.nan})
ext = pd.DataFrame(ext)
ext["ext_q"] = multipletests(ext.ext_p.fillna(1), method="fdr_bh")[1]

card = sig[["Feature", "Joint", "Channel", "LMM_coef_group_pooled", "FDR_Q_pooled"]].merge(ext, on="Feature")
card["same_sign"] = np.sign(card.ext_coef) == np.sign(card.LMM_coef_group_pooled)
card["replicated"] = (card.ext_q < 0.05) & card.same_sign
sd = pooled_i.groupby("subject")[SIG].mean().std()
card["effect_sd"] = card.LMM_coef_group_pooled / card.Feature.map(sd)
card.sort_values(["replicated", "FDR_Q_pooled"], ascending=[False, True]).to_csv(OUT / "sig42_cards.csv", index=False)

S = {"n_external_subjects": int(pooled_e.subject.nunique()), "n_features": len(card),
     "n_replicated": int(card.replicated.sum()), "n_same_sign": int(card.same_sign.sum()),
     "replicated_by_joint": card[card.replicated].groupby("Joint").size().to_dict()}
(OUT / "external_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
