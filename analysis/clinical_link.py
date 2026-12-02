"""Additional clinical associations, internal-set patients (age-adjusted partial Spearman, as clinical_link_base.py).

Clinical values (analysis_sets/clinical_extra.csv): MDS-UPDRS part III upper- and lower-limb subtotals and, for upper-limb
items, the right-minus-left difference.
  1. lower-limb subtotal                              vs armrot = (arm_rot_l_mean + arm_rot_r_mean) / 2
  2. upper-limb score per side: L = (total - (R - L)) / 2, R = (total + (R - L)) / 2
       arm_rot_l_mean vs left score, arm_rot_r_mean vs right score
  3. asymmetry: d_arm = arm_rot_l_mean - arm_rot_r_mean vs the left-minus-right score, -(R - L), for
       rigidity, bradykinesia (finger tapping + hand movements + pronation-supination) and the upper-limb total
Output: output/clinical_link.csv (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import pandas as pd
from clinical_link_base import armrot, pspear, pspear_ci

ti = armrot(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
u = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").reindex(ti.index)
up_L = (u.updrs3_upper - u.updrs3_upper_r_minus_l) / 2
up_R = (u.updrs3_upper + u.updrs3_upper_r_minus_l) / 2
d_arm = ti.arm_rot_l_mean - ti.arm_rot_r_mean
rows = []
for name, x, y in [
    ("lower-limb subtotal vs armrot", u.updrs3_lower, ti.armrot),
    ("left upper-limb score vs arm_rot_l_mean", up_L, ti.arm_rot_l_mean),
    ("right upper-limb score vs arm_rot_r_mean", up_R, ti.arm_rot_r_mean),
    ("rigidity L-R vs d_arm", -u.rigidity_upper_r_minus_l, d_arm),
    ("bradykinesia L-R vs d_arm", -u.bradykinesia_upper_r_minus_l, d_arm),
    ("upper-limb total L-R vs d_arm", -u.updrs3_upper_r_minus_l, d_arm),
]:
    r, p, n = pspear(x, y, ti.age)
    lo, hi = pspear_ci(r, n)
    rows.append({"analysis": name, "rho_age_adj": round(r, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3), "p": round(p, 4), "n": n})
res = pd.DataFrame(rows)
res.to_csv(OUT / "clinical_link.csv", index=False)
print(res.to_string(index=False))
print("PD n =", len(ti), "| zero asymmetry score (rigidity, bradykinesia, upper-limb total):",
      int((u.rigidity_upper_r_minus_l == 0).sum()), int((u.bradykinesia_upper_r_minus_l == 0).sum()),
      int((u.updrs3_upper_r_minus_l == 0).sum()))
