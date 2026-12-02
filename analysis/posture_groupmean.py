"""Group-mean OpenSim motions of the internal set, used to draw Figure 3 (aggregates only).
Strides as in the primary analysis (selected trial, stride_index <= 2). Every coordinate over the left-foot cycle, so that
the whole body is in phase; each stride time-normalised to 101 points; angles wrapped to +-180 deg and strides with
|angle| > 90 deg excluded per coordinate; pelvis_rotation centred on its stride mean, pelvis_tx and pelvis_tz set to 0,
pelvis_ty centred. Participant curve = mean of that participant's strides; group curve = mean of participant curves.
Outputs (output/posture/): HC_mean_cycle.mot, PD_mean_cycle.mot (one cycle, pooled mean stride time);
HC_mean_posture.mot, PD_mean_posture.mot (cycle mean of each coordinate); summary.csv (group means and n)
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

T = float(np.mean(dur)); TY = float(np.mean(ty_all))
curves, nsub = {}, {}
for grp, lab in (("Control", "HC"), ("Parkinson", "PD")):
    D = {}
    for c in COLS:
        if c in ("pelvis_tx", "pelvis_tz"):
            D[c] = np.zeros_like(G); continue
        Y = np.array([np.mean(v, axis=0) for (gg, s, cc), v in subj.items() if gg == grp and cc == c])
        D[c] = Y.mean(0) + (TY if c == "pelvis_ty" else 0)
        nsub[(lab, c)] = len(Y)
    curves[lab] = pd.DataFrame(D)[COLS]


def write_mot(path, df, t):
    hdr = [path.stem, "version=1", f"nRows={len(df)}", f"nColumns={len(df.columns) + 1}", "inDegrees=yes", "endheader",
           "\t".join(["time"] + list(df.columns))]
    rows = ["\t".join([f"{ti:.6f}"] + [f"{v:.6f}" for v in row]) for ti, row in zip(t, df.to_numpy())]
    path.write_text("\n".join(hdr + rows) + "\n")


for lab, df in curves.items():
    write_mot(POSTURE_DIR / f"{lab}_mean_cycle.mot", df, G / 100 * T)
    still = pd.DataFrame([df.mean().to_numpy()] * 2, columns=df.columns)
    write_mot(POSTURE_DIR / f"{lab}_mean_posture.mot", still, [0.0, 1.0])

ARM = ["arm_flex_l", "arm_add_l", "arm_rot_l", "elbow_flex_l", "pro_sup_l", "arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r",
       "lumbar_extension"]
summ = pd.DataFrame({c: {"HC_mean": curves["HC"][c].mean(), "PD_mean": curves["PD"][c].mean(),
                         "PD_minus_HC": curves["PD"][c].mean() - curves["HC"][c].mean(),
                         "n_HC": nsub[("HC", c)], "n_PD": nsub[("PD", c)]} for c in ARM}).T.round(2)
summ.to_csv(POSTURE_DIR / "summary.csv")
print(summ.to_string()); print("stride time", round(T, 3), "s; pelvis_ty", round(TY, 3), "m")
