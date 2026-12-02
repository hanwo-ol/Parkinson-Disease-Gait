"""Sign conventions checked against angles computed from the OpenCap virtual markers (Supplementary Table S1).
60 trials (6m_1 and 6m_2) of 30 participants recorded for the internal set: the first 20 patients and the first 10
controls in the clinical file. In each trial the inverse-kinematics coordinate is correlated frame by frame (Pearson r)
with a geometric angle (OpenSim frame: x forward, y up, z right):
  arm_add_{r,l}    abduction of the shoulder-elbow vector in the frontal plane of the trunk (negative r: + = adduction)
  pro_sup_{r,l}    angle between the elbow and wrist axes about the forearm (negative r: + = supination)
  lumbar_rotation  yaw of the shoulder line relative to the ASIS line (positive r: + = leftward trunk rotation)
  lumbar_bending   lateral tilt of C7 relative to mid-ASIS in the pelvis frame (positive r: + = bending to the right)
Output: output/sign_check_base.json (median within-trial r and share of trials with that sign)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

# participants recorded for the internal set, in file order: the first 20 patients (UUH) and the first 10 controls
clin = pd.read_csv(CLINICAL_INTERNAL).subject.tolist()
rng = np.random.default_rng(0)
subs = [s for s in clin if s.startswith("UUH")][:20] + [s for s in clin if not s.startswith("UUH")][:10]


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_trc(p):
    L = p.read_text(encoding="latin-1").splitlines()
    names = [n for n in L[3].split("\t")[2:] if n.strip()]
    d = pd.read_csv(p, sep="\t", skiprows=5, header=None, encoding="latin-1").apply(pd.to_numeric, errors="coerce").iloc[:, 2:2 + 3 * len(names)].to_numpy(float)
    return {n: d[:, 3 * k:3 * k + 3] for k, n in enumerate(names)}


def read_mot(p):
    L = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
dot = lambda a, b: (a * b).sum(1)
R = {k: [] for k in ["arm_add_r", "arm_add_l", "pro_sup_r", "pro_sup_l", "lumbar_rotation", "lumbar_bending"]}
for s in subs:
    for tr in ("6m_1", "6m_2"):
        pt, pm = site_dir(s) / f"{tr}.trc", site_dir(s) / f"{tr}.mot"
        if not (pt.exists() and pm.exists()):
            continue
        M, q = read_trc(pt), read_mot(pm)
        n = min(len(q), len(M["C7_study"]))
        M = {k: v[:n] for k, v in M.items()}; q = q.iloc[:n]
        asis_mid = (M["r.ASIS_study"] + M["L.ASIS_study"]) / 2
        sh_mid = (M["r_shoulder_study"] + M["L_shoulder_study"]) / 2
        up = unit(M["C7_study"] - asis_mid)
        for side, S in (("r", "r"), ("l", "L")):
            sh, other = M[f"{S}_shoulder_study"], M[("L" if S == "r" else "r") + "_shoulder_study"]
            out = sh - other; out = unit(out - dot(out, up)[:, None] * up)
            elb = (M[f"{S}_lelbow_study"] + M[f"{S}_melbow_study"]) / 2
            wr = (M[f"{S}_lwrist_study"] + M[f"{S}_mwrist_study"]) / 2
            v = elb - sh
            abd = np.degrees(np.arctan2(dot(v, out), dot(v, -up)))
            R[f"arm_add_{side}"].append(np.corrcoef(abd, q[f"arm_add_{side}"])[0, 1])
            fa = unit(wr - elb)
            ea = M[f"{S}_melbow_study"] - M[f"{S}_lelbow_study"]; ea = unit(ea - dot(ea, fa)[:, None] * fa)
            wa = M[f"{S}_mwrist_study"] - M[f"{S}_lwrist_study"]; wa = unit(wa - dot(wa, fa)[:, None] * fa)
            ang = np.degrees(np.arccos(np.clip(dot(ea, wa), -1, 1)))
            R[f"pro_sup_{side}"].append(np.corrcoef(ang, q[f"pro_sup_{side}"])[0, 1])
        pel_r = unit(M["r.ASIS_study"] - M["L.ASIS_study"]); pel_r = unit(pel_r - dot(pel_r, up)[:, None] * up)
        sh_r = unit(M["r_shoulder_study"] - M["L_shoulder_study"]); sh_r = unit(sh_r - dot(sh_r, up)[:, None] * up)
        yaw = np.degrees(np.arctan2(dot(np.cross(pel_r, sh_r), up), dot(pel_r, sh_r)))
        R["lumbar_rotation"].append(np.corrcoef(yaw, q["lumbar_rotation"])[0, 1])
        # pelvis frame from pelvis markers only (the earlier proxy projected C7 - mid-ASIS onto an axis made orthogonal
        # to that same vector, so it was identically 0); up = right x forward (OpenSim: x forward, y up, z right)
        p_r = unit(M["r.ASIS_study"] - M["L.ASIS_study"])
        p_f = unit(asis_mid - (M["r.PSIS_study"] + M["L.PSIS_study"]) / 2); p_f = unit(p_f - dot(p_f, p_r)[:, None] * p_r)
        p_up = np.cross(p_r, p_f)
        t = M["C7_study"] - asis_mid
        bend = np.degrees(np.arctan2(dot(t, p_r), dot(t, p_up)))
        R["lumbar_bending"].append(np.corrcoef(bend, q["lumbar_bending"])[0, 1])
S = {k: {"n_trials": len(v), "median_r": float(np.nanmedian(v)), "frac_positive": float(np.mean(np.array(v) > 0))} for k, v in R.items()}
(OUT / "sign_check_base.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
