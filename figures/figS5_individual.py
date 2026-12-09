"""Supplementary Figure S5: upper-arm rotation by participant, internal and external sets.
armrot = participant mean of (arm_rot_l_mean + arm_rot_r_mean) / 2 (pooled features, mean over strides).
Horizontal lines: group medians. Post hoc: Mann-Whitney U test (two-sided) and Hodges-Lehmann shift (PD - HC) with a
percentile bootstrap CI (2,000 resamples of participants within each group, seed 1; internal set first); share of
patients above the HC median.
Outputs: output/figureS5_individual.png, output/individual_values.json (aggregates only)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats

from stride_capped_common import load_feature_clinical_pair, find_ipsi_contra_pairs, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV
from pooled_feature_lmm_fdr import pooled_feature_name

HC_C, PD_C, INK, MUTED, GRID = "#2f6f8f", "#c26a1b", "#1d2433", "#5b6478", "#e3e6ec"
plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False})


def armrot(fc, cc):
    df, cols = load_feature_clinical_pair(fc, cc)
    w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols)
         if pooled_feature_name(i, c, j, s) in ("arm_rot_l_mean", "arm_rot_r_mean")}
    t = pd.DataFrame(w).assign(subject=df.subject.values, y=df.target_binary.values).groupby("subject").mean()
    t["armrot"] = t[["arm_rot_l_mean", "arm_rot_r_mean"]].mean(axis=1)
    return t


def hl(x, y):
    return float(np.median(np.subtract.outer(x, y)))


def swarm(v, dx=0.06, dy=1.9):
    """Horizontal offsets for a beeswarm: each point takes the first of 0, +dx, -dx, +2dx, ... that keeps it at least
    dx (x) or dy (degrees) away from the points already placed."""
    xs = np.zeros(len(v)); placed = []
    candidates = [0.0] + [s * k * dx for k in range(1, 20) for s in (1, -1)]
    for i in np.argsort(v):
        xs[i] = next(c for c in candidates
                     if all(abs(v[i] - v[j]) >= dy or abs(c - xs[j]) >= dx for j in placed))
        placed.append(i)
    return xs


rng = np.random.default_rng(1)
S = {}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
for ax, (name, fc, cc), letter in zip(axes, [("internal", TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV),
                                             ("external", VAL_FEATURES_CSV, VAL_CLINICAL_CSV)], "ab"):
    t = armrot(fc, cc)
    x, y = t.armrot[t.y == 1].to_numpy(), t.armrot[t.y == 0].to_numpy()
    U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    bs = [hl(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(2000)]
    S[name] = {"n_hc": len(y), "n_pd": len(x), "median_hc": float(np.median(y)), "median_pd": float(np.median(x)),
               "share_pd_above_hc_median": float((x > np.median(y)).mean()), "mw_U": float(U), "mw_p": float(p),
               "hl_shift": hl(x, y), "hl_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    ax.axhline(0, color=GRID, lw=1.2, zorder=0)
    for k, (v, col) in enumerate(((y, HC_C), (x, PD_C))):
        ax.scatter(k + swarm(v), v, s=34, color=col, alpha=0.8, edgecolor="white", linewidth=0.5, zorder=2)
        ax.plot([k - 0.34, k + 0.34], [np.median(v)] * 2, color=INK, lw=2.4, zorder=3)
    ax.set_xticks([0, 1], [f"HC (n = {len(y)})", f"PD (n = {len(x)})"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(letter, loc="left", fontsize=12, fontweight="bold", color=INK)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
axes[0].set_ylabel("Upper-arm rotation (°)", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(OUT / "figureS5_individual.png", dpi=300, facecolor="white"); plt.close(fig)
(OUT / "individual_values.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print(json.dumps(S, indent=1))
