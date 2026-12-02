"""Shoulder posture of the median participant of each group (internal set), used to draw Figure 3.
Same processing as posture_groupmean.py. For each group, the participant closest to the group median of upper-arm rotation
(mean of both arms) is taken; only the shoulder coordinates are replaced, all other coordinates are the pooled mean.
Outputs (output/posture/): HC_ and PD_median_shoulder_cycle.mot, HC_ and PD_median_shoulder_posture.mot,
summary_median_shoulder.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
from pathlib import Path
import sys
import numpy as np, pandas as pd

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV

G = np.linspace(0, 100, 101)

clin = pd.read_csv(CLINICAL_INTERNAL).set_index("subject").group
st = pd.read_csv(STRIDE_SERIES_INTERNAL)
st = st[st.subject.isin(clin.index) & (st.stride_index <= 2)]
k = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)[0][["subject", "trial", "stride_index"]]
st = st.merge(k, on=["subject", "trial", "stride_index"], how="inner")
assert len(st) == 207


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_mot(p):
    lines = p.read_text(encoding="latin-1").splitlines()
    i = next(j for j, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


def left_window(r):
    if r.leading_side.lower() == "l":
        return r.t_start, r.t_end
    return r.contra_t_start, r.contra_t_end


COLS = None
subj, dur, ty_all = {}, [], []
for (s, tr), g in st.groupby(["subject", "trial"]):
    p = site_dir(s) / f"{tr}.mot"
    if not p.exists():
        continue
    m = read_mot(p)
    COLS = COLS or [c for c in m.columns if c != "time"]
    for _, r in g.iterrows():
        t0, t1 = left_window(r)
        if not (np.isfinite(t0) and np.isfinite(t1)):
            continue
        w = m[(m.time >= t0) & (m.time <= t1)]
        if len(w) < 10:
            continue
        x = (w.time - t0) / (t1 - t0) * 100
        dur.append(t1 - t0)
        for c in COLS:
            v = w[c].to_numpy(dtype=float)
            if c in ("pelvis_tx", "pelvis_tz"):
                continue
            if c == "pelvis_ty":
                ty_all.append(v.mean()); y = np.interp(G, x, v - v.mean())
            else:
                v = (v + 180) % 360 - 180
                if c == "pelvis_rotation":
                    v = v - v.mean()
                if np.abs(v).max() > 90:
                    continue
                y = np.interp(G, x, v)
            subj.setdefault((clin[s], s, c), []).append(y)

def write_mot(path, df, t):
    hdr = [path.stem, "version=1", f"nRows={len(df)}", f"nColumns={len(df.columns) + 1}", "inDegrees=yes", "endheader",
           "\t".join(["time"] + list(df.columns))]
    rows = ["\t".join([f"{ti:.6f}"] + [f"{v:.6f}" for v in row]) for ti, row in zip(t, df.to_numpy())]
    path.write_text("\n".join(hdr + rows) + "\n")



T = float(np.mean(dur)); TY = float(np.mean(ty_all))
SH = ["arm_flex_l", "arm_add_l", "arm_rot_l", "arm_flex_r", "arm_add_r", "arm_rot_r"]


def scurve(grp, s, c):
    v = subj.get((grp, s, c)); return None if v is None else np.mean(v, axis=0)


# common body for both groups: pooled mean over all participants (HC and PD) for every non-shoulder coordinate
base = {}
for c in COLS:
    if c in ("pelvis_tx", "pelvis_tz"):
        base[c] = np.zeros_like(G); continue
    Y = np.array([np.mean(v, axis=0) for (gg, s, cc), v in subj.items() if cc == c])
    base[c] = Y.mean(0) + (TY if c == "pelvis_ty" else 0)

# median subject per group: participant whose mean of left and right arm_rot (stride mean) is closest to the group median;
# must have curves for all six shoulder coordinates
info = {}
for grp, lab in (("Control", "HC"), ("Parkinson", "PD")):
    ss = sorted({s for (gg, s, c) in subj if gg == grp})
    val = {s: np.mean([scurve(grp, s, "arm_rot_l").mean(), scurve(grp, s, "arm_rot_r").mean()]) for s in ss
           if all(scurve(grp, s, c) is not None for c in SH)}
    med = float(np.median(list(val.values())))
    pick = min(val, key=lambda s: abs(val[s] - med))
    D = dict(base)
    for c in SH:
        D[c] = scurve(grp, pick, c)
    df = pd.DataFrame(D)[COLS]
    write_mot(POSTURE_DIR / f"{lab}_median_shoulder_cycle.mot", df, G / 100 * T)
    write_mot(POSTURE_DIR / f"{lab}_median_shoulder_posture.mot", pd.DataFrame([df.mean().to_numpy()] * 2, columns=COLS), [0.0, 1.0])
    info[lab] = {"n_candidates": len(val), "group_median_armrot": round(med, 2), "picked_armrot": round(val[pick], 2),
                 **{f"picked_{c}_mean": round(float(D[c].mean()), 2) for c in SH}}
out = pd.DataFrame(info); out.to_csv(POSTURE_DIR / "summary_median_shoulder.csv"); print(out.to_string())
