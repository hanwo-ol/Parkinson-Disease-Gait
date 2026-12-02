"""Supplementary Figures S3 and S4.
S3: Spearman correlation of the 14 significant upper-arm rotation features and eigenvalue shares (as pca14.py).
S4: the 42 significant features, effect in the internal vs the external set (sig42_cards.csv; d = beta_group / SD of the
participant means of the feature in the internal set, in both sets).
Outputs: output/figureS3_pca.png, output/figureS4_external42.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV
from stride_capped_common import find_ipsi_contra_pairs
from pooled_feature_lmm_fdr import pooled_feature_name
from pooled_wide import build_pooled_wide_df

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 10})
INK, MUTED = "#1d2433", "#6b7385"
ORANGE, BROWN, GREY = "#C26A1B", "#7a3d0b", "#8a93a6"

# ---------------------------------------------------------------- S1: 14 arm_rot features
F14 = pd.read_csv(OUT / "forest_armrot14.csv").Feature.tolist()
df, cols = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)
w = {pooled_feature_name(i, c, j, s): df[i].fillna(df[c]) for i, c, j, s in find_ipsi_contra_pairs(cols) if pooled_feature_name(i, c, j, s) in F14}
t = pd.DataFrame(w).assign(subject=df.subject.values).groupby("subject").mean()[F14]
L = np.array(["_l_" in f for f in F14])
R = t.corr(method="spearman").to_numpy()
lam = np.clip(np.sort(np.linalg.eigvalsh(R))[::-1], 0, None)
share = lam / lam.sum() * 100
ref = json.load(open(OUT / "pca14.json"))["pooled"]["pc_shares_top3"]
assert np.allclose(np.round(share[:3] / 100, 3), ref), (share[:3], ref)

fig = plt.figure(figsize=(11.5, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.55)
ax = fig.add_subplot(gs[0])
im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
lab = [f.replace("arm_rot_", "") for f in F14]
ax.set_xticks(range(len(F14)), lab, rotation=90, fontsize=8.5); ax.set_yticks(range(len(F14)), lab, fontsize=8.5)
nl = int(L.sum())
for x0, n in ((0, nl), (nl, len(F14) - nl)):
    ax.add_patch(Rectangle((x0 - 0.5, x0 - 0.5), n, n, fill=False, ec=INK, lw=2))
ax.text(nl / 2 - 0.5, -1.0, "left arm", ha="center", fontsize=10, fontweight="bold")
ax.text(nl + (len(F14) - nl) / 2 - 0.5, -1.0, "right arm", ha="center", fontsize=10, fontweight="bold")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("Spearman r")
ax.set_title("a", loc="left", fontweight="bold", fontsize=13, pad=22)
a2 = fig.add_subplot(gs[1])
k = np.arange(1, len(lam) + 1)
a2.bar(k, share, color=["#2f6f8f" if i < 2 else "#b3bac8" for i in range(len(k))], width=0.7)
a2.plot(k, np.cumsum(share), color=INK, marker="o", ms=4, lw=1.4, label="Cumulative")
for i in (0, 1):
    a2.text(k[i] + 0.35, np.cumsum(share)[i] - 1.5, f"{np.cumsum(share)[i]:.0f}%", ha="left", va="top", fontsize=9.5)
a2.set_xticks(k); a2.set_ylim(0, 108); a2.set_xlabel("Principal component"); a2.set_ylabel("Variance explained (%)")
a2.spines[["top", "right"]].set_visible(False); a2.legend(frameon=False, loc="center right", fontsize=9)
a2.set_title("b", loc="left", fontweight="bold", fontsize=13, pad=22)
fig.savefig(OUT / "figureS3_pca.png", dpi=300, facecolor="white", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- S3: 42 features, internal vs external
card = pd.read_csv(OUT / "sig42_cards.csv")
assert len(card) == 42 and card.replicated.sum() == 15
card["ext_sd"] = card.effect_sd * card.ext_coef / card.LMM_coef_group_pooled
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, a2 = plt.subplots(figsize=(7.2, 7.2))
jc = {"arm_rot": ORANGE, "arm_add": BROWN}
for _, r in card.iterrows():
    c = jc.get(r.Joint, GREY)
    a2.scatter(r.effect_sd, r.ext_sd, s=62, zorder=3, facecolor=c if r.replicated else "white", edgecolor=c, lw=1.5)
lim = 1.6
a2.plot([-lim, lim], [-lim, lim], ls="--", color=MUTED, lw=0.9, zorder=1)
a2.axhline(0, color="#b3bac8", lw=0.8); a2.axvline(0, color="#b3bac8", lw=0.8)
a2.set_xlim(-lim, lim); a2.set_ylim(-lim, lim); a2.set_aspect("equal")
a2.set_xlabel("Effect in the internal set (d)"); a2.set_ylabel("Effect in the external set (d)")
h = [Line2D([], [], marker="o", ls="", color=ORANGE, label="arm_rot"), Line2D([], [], marker="o", ls="", color=BROWN, label="arm_add"),
     Line2D([], [], marker="o", ls="", color=GREY, label="Other angles"),
     Line2D([], [], marker="o", ls="", mfc="#555", mec="#555", label="Replicated"),
     Line2D([], [], marker="o", ls="", mfc="white", mec="#555", label="Not replicated")]
a2.legend(handles=h, frameon=False, fontsize=9.5, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "figureS4_external42.png", dpi=300, facecolor="white"); plt.close(fig)
print("PC shares", share[:3].round(1))
