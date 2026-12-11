"""Figure 5: external replication.
(a) group coefficients with 95% CI of the 14 significant upper-arm rotation features, internal vs external set
    (output/forest_armrot14.csv, external_replication.py);
(b) external-set gait-cycle curves of arm_rot_l and arm_rot_r (strides of the primary analysis; each arm over the gait cycle
    of its own side, as in Figure 4; strides with |angle| > 90 deg excluded per side; participant curve = mean of strides;
    group mean +- 95% CI; not covariate-adjusted).
Output: output/figure5_external.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import stride_capped_common as scc
from pooled_wide import build_pooled_wide_df
from stride_capped_common import VAL_FEATURES_CSV, VAL_CLINICAL_CSV

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED, GRID = "#1d2433", "#6b7385", "#e6e9ef"
INT, EXT, PDC, HCC = "#6b4fa0", "#2a9d8f", "#C26A1B", "#2f6f8f"

fr = pd.read_csv(OUT / "forest_armrot14.csv")
assert len(fr) == 14

scc.FEATURES_CSV, scc.CLINICAL_CSV = VAL_FEATURES_CSV, VAL_CLINICAL_CSV
pe, _ = build_pooled_wide_df()
grp_e = pe.groupby("subject").target_binary.first()
ste = pd.read_csv(STRIDE_SERIES_EXTERNAL)
ste = ste[ste.subject.isin(grp_e.index) & (ste.stride_index <= 2)]
from stride_capped_common import load_feature_clinical_pair   # strides of the primary analysis
_k = load_feature_clinical_pair(VAL_FEATURES_CSV, VAL_CLINICAL_CSV)[0][["subject", "trial", "stride_index"]]
ste = ste.merge(_k, on=["subject", "trial", "stride_index"], how="inner")
assert len(ste) == 92
G = np.linspace(0, 100, 101); CHC = ["arm_rot_l", "arm_rot_r"]; cache = {}


def _mot(path):
    lines = path.read_text(encoding="latin-1").splitlines()
    k = next(j for j, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(path, sep=r"\s+", skiprows=k + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


for (sj, tr), g in ste.groupby(["subject", "trial"]):
    pth = MOTION_ROOT / "JBUH" / sj / f"{tr}.mot"
    if not pth.exists():
        continue
    mm = _mot(pth)
    for _, r in g.iterrows():
        for c in CHC:
            # each arm over the gait cycle of its own side, as in Figure 4
            t0, t1 = (r.t_start, r.t_end) if c[-1] == r.leading_side.lower() else (r.contra_t_start, r.contra_t_end)
            if not (np.isfinite(t0) and np.isfinite(t1)):
                continue
            w = mm[(mm.time >= t0) & (mm.time <= t1)]
            if len(w) < 10:
                continue
            xx = (w.time - t0) / (t1 - t0) * 100
            v = (w[c].to_numpy() + 180) % 360 - 180
            if np.abs(v).max() > 90:
                continue
            cache.setdefault((sj, c), []).append(np.interp(G, xx, v))

fig = plt.figure(figsize=(15, 7.0))
gsf = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.32, wspace=0.22)

# ---------------------------------------------------------------- (a) forest plot
a1 = fig.add_subplot(gsf[:, 0])
cur, y, heads = len(fr) + 1, np.zeros(len(fr)), []
for sd, lab in (("l", "Left arm (arm_rot_l)"), ("r", "Right arm (arm_rot_r)")):
    idx = np.flatnonzero(fr.side.values == sd)
    heads.append((cur, lab)); cur -= 1
    for j, i in enumerate(idx):
        y[i] = cur; cur -= 1
        if j % 2 == 0:
            a1.axhspan(y[i] - 0.5, y[i] + 0.5, color="#f3f4f6", lw=0, zorder=0)
a1.set_ylim(-0.5, len(fr) + 1.6)
for hy, ht in heads:
    a1.text(0.005, hy, ht, transform=a1.get_yaxis_transform(), fontsize=10.5, fontweight="bold", color=INK, va="center")
for dy, pre, col in [(0.17, "int", INT), (-0.17, "ext", EXT)]:
    a1.hlines(y + dy, fr[f"{pre}_lo"], fr[f"{pre}_hi"], color=col, lw=1.8)
    fill = [col if (pre == "int" or r) else "white" for r in fr.replicated]
    a1.scatter(fr[f"{pre}_b"], y + dy, facecolor=fill, edgecolor=col, lw=1.5, s=38, zorder=3)
a1.axvline(0, color=MUTED, lw=0.9)
a1.set_yticks(y, fr.Feature, fontsize=9.5)
a1.set_xlabel("β$_\\mathrm{group}$, PD − HC (°)")
a1.grid(axis="x", color=GRID); a1.set_axisbelow(True)
h = [Line2D([], [], marker="o", color=INT, label="Internal set"),
     Line2D([], [], marker="o", color=EXT, label="External set, q < 0.05"),
     Line2D([], [], marker="o", color=EXT, mfc="white", mew=1.5, label="External set, q ≥ 0.05")]
a1.legend(handles=h, frameon=False, loc="upper left", bbox_to_anchor=(-0.01, -0.07), fontsize=9.5, ncol=3)
a1.set_title("a  Group coefficients of upper-arm rotation features", loc="left", fontweight="bold", fontsize=12.5)

# ---------------------------------------------------------------- (b) external curves
axs = []
gsb = gsf[:, 1].subgridspec(3, 1, height_ratios=[0.06, 1, 1], hspace=0.38)   # empty top row leaves room for the panel header
for k, c in enumerate(CHC):
    ax = fig.add_subplot(gsb[k + 1]); axs.append(ax)
    for gv, col, lab in ((0, HCC, "HC"), (1, PDC, "PD")):
        Y = np.array([np.mean(cache[(sj, c)], axis=0) for sj in grp_e.index if (sj, c) in cache and grp_e[sj] == gv])
        mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(len(Y))
        ax.fill_between(G, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.18, lw=0)
        ax.plot(G, mu, color=col, lw=2.3, label=lab)
        print(c, lab, "n =", len(Y))
    ax.set_title(c, loc="left", fontsize=11)
    ax.set_ylabel("Angle (°)"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0, 100)
    if k == 1:
        ax.set_xlabel("Gait cycle (%)")
    else:
        ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
for a in axs:
    a.set_ylim(lo, hi)   # same vertical scale for left and right
fig.canvas.draw()
ta = a1.title.get_window_extent().transformed(fig.transFigure.inverted())
fig.text(axs[0].get_position().x0, ta.y0, "b  External set: gait-cycle curves", fontsize=12.5, fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "figure5_external.png", dpi=300, facecolor="white", bbox_inches="tight"); plt.close(fig)
print("saved")
