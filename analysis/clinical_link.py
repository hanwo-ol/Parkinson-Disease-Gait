"""Lower-limb subtotal, internal-set patients (Results, Clinical associations; age-adjusted partial Spearman, as
clinical_link_base.py): MDS-UPDRS part III lower-limb subtotal (analysis_sets/clinical_extra.csv) vs
armrot = (arm_rot_l_mean + arm_rot_r_mean) / 2.
Output: output/clinical_link.csv (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import pandas as pd
from clinical_link_base import armrot, pspear, pspear_ci

ti = armrot(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
u = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").reindex(ti.index)
r, p, n = pspear(u.updrs3_lower, ti.armrot, ti.age)
lo, hi = pspear_ci(r, n)
res = pd.DataFrame([{"analysis": "lower-limb subtotal vs armrot", "rho_age_adj": round(r, 3), "ci_low": round(lo, 3),
                     "ci_high": round(hi, 3), "p": round(p, 4), "n": n}])
res.to_csv(OUT / "clinical_link.csv", index=False)
print(res.to_string(index=False))
