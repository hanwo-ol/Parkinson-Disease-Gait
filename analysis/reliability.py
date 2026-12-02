"""Trial-to-trial consistency of upper-arm rotation within a session (Results, Sensitivity analyses).
Per trial: (arm_rot_l + arm_rot_r) / 2 averaged over the first two strides (.mot files; strides with |angle| > 90 deg
excluded per side). First two available 6-m trials per participant. ICC(2,1) (two-way random, absolute agreement, single
measure) with participant bootstrap 95% CI (B = 2,000); SEM = SD * sqrt(1 - ICC); MDC95 = 1.96 * sqrt(2) * SEM.
Output: output/reliability.json (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV

ST = pd.concat([pd.read_csv(STRIDE_SERIES_INTERNAL),
                pd.read_csv(STRIDE_SERIES_EXTERNAL)])
ST = ST[ST.stride_index <= 2]


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_mot(p):
    L = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


def trial_value(s, tr, g):
    p = site_dir(s) / f"{tr}.mot"
    if not p.exists():
        return np.nan
    m = read_mot(p)
    side = {"l": [], "r": []}
    for _, r in g.iterrows():
        w = m[(m.time >= r.t_start) & (m.time <= r.t_end)]
        if len(w) < 10:
            continue
        for k in side:
            v = (w[f"arm_rot_{k}"].to_numpy() + 180) % 360 - 180
            if np.abs(v).max() <= 90:
                side[k].append(v.mean())
    if not side["l"] or not side["r"]:
        return np.nan
    return (np.mean(side["l"]) + np.mean(side["r"])) / 2


def icc21(X):
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def summarize(X, rng):
    icc = icc21(X)
    boot = [icc21(X[rng.integers(0, len(X), len(X))]) for _ in range(2000)]
    sem = X.std(ddof=1) * np.sqrt(1 - icc)
    return {"n": int(len(X)), "icc21": float(icc), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "sem_deg": float(sem), "mdc95_deg": float(1.96 * np.sqrt(2) * sem), "mean_abs_diff_deg": float(np.abs(X[:, 0] - X[:, 1]).mean())}


rng = np.random.default_rng(20261021)
S = {}
for name, (fc, cc) in {"internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV), "external": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    df, _ = load_feature_clinical_pair(fc, cc)
    grp = df.groupby("subject").target_binary.first()
    rows = []
    for s in grp.index:
        g = ST[ST.subject == s]
        vals = []
        for tr in sorted(g.trial.unique()):
            v = trial_value(s, tr, g[g.trial == tr])
            if np.isfinite(v):
                vals.append(v)
            if len(vals) == 2:
                break
        if len(vals) == 2:
            rows.append({"subject": s, "y": int(grp[s]), "t1": vals[0], "t2": vals[1]})
    t = pd.DataFrame(rows)
    R = {"n_subjects_locked": int(len(grp)), "n_with_two_trials": int(len(t)), "all": summarize(t[["t1", "t2"]].to_numpy(), rng)}
    for lab, yv in (("PD", 1), ("HC", 0)):
        R[lab] = summarize(t.loc[t.y == yv, ["t1", "t2"]].to_numpy(), rng)
    S[name] = R
(OUT / "reliability.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
for k, v in S.items():
    print(k, "n2 =", v["n_with_two_trials"], "/", v["n_subjects_locked"])
    for lab in ("all", "PD", "HC"):
        r = v[lab]
        print(f"  {lab}: n={r['n']} ICC(2,1)={r['icc21']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] SEM={r['sem_deg']:.1f}° MDC95={r['mdc95_deg']:.1f}° mean|diff|={r['mean_abs_diff_deg']:.1f}°")
