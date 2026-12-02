"""Sign convention of upper-arm rotation (Supplementary Table S1), added to sign_check_base.json.
In the same 60 trials, arm_rot_r and arm_rot_l are correlated frame by frame with the angle of the elbow epicondyle axis
about the humerus in the trunk frame (positive when the lateral epicondyle points forward, i.e. internal rotation).
Output: output/sign_check.json
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json
from pathlib import Path
import numpy as np, pandas as pd
from sens_geom import read_trc, marker_rot, site_dir

# participants recorded for the internal set, in file order: the first 20 patients (UUH) and the first 10 controls
clin = pd.read_csv(CLINICAL_INTERNAL).subject.tolist()
subs = [s for s in clin if s.startswith("UUH")][:20] + [s for s in clin if not s.startswith("UUH")][:10]


def read_mot(p):
    L = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


R = {"arm_rot_r": [], "arm_rot_l": []}
for s in subs:
    for tr in ("6m_1", "6m_2"):
        pt, pm = site_dir(s) / f"{tr}.trc", site_dir(s) / f"{tr}.mot"
        if not (pt.exists() and pm.exists()):
            continue
        _, M = read_trc(pt)
        q = read_mot(pm)
        n = min(len(q), len(M["C7_study"]))
        M = {k: v[:n] for k, v in M.items()}; q = q.iloc[:n]
        for side in ("r", "l"):
            R[f"arm_rot_{side}"].append(np.corrcoef(marker_rot(M, side), q[f"arm_rot_{side}"])[0, 1])
S = json.loads((OUT / "sign_check_base.json").read_text(encoding="utf-8"))
S.update({k: {"n_trials": len(v), "median_r": float(np.nanmedian(v)), "frac_positive": float(np.mean(np.array(v) > 0))} for k, v in R.items()})
(OUT / "sign_check.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps({k: S[k] for k in R}, indent=1))
