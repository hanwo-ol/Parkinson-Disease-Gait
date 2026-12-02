"""Figure 2: PD - HC differences by joint angle, internal set, on two body diagrams.
(a) number of significant features (q < 0.05) among the 32 features of each angle;
(b) largest |d| among the angle's 32 features, d = beta_group / SD of the feature across all strides.
Outputs: output/figure2_body_map.png, output/fig2_body_maxd.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import re
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from body_map import ROWS, INK, R, draw_body

import sys
from pooled_wide import build_pooled_wide_df
plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 10})
pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv").set_index("Feature")


def channel_of(f):
    side = f[len(pl.Joint[f]) + 1:].split("_")[0]
    return f"{pl.Joint[f]}_{side}" if side in ("l", "r") else pl.Joint[f]


ch = pd.Series([channel_of(f) for f in pl.index], index=pl.index)
assert (ch.value_counts() == 32).all() and set(ch) == set(ROWS)
tot = (pl.FDR_Q_pooled < 0.05).groupby(ch).sum().reindex(ROWS).astype(int)
assert tot.sum() == 42

pi, _ = build_pooled_wide_df()
ad = pd.Series({f: abs(pl.loc[f, "LMM_coef_group_pooled"] / pi[f].std()) for f in pl.index})
mx = ad.groupby(ch).max().reindex(ROWS)
arg = ad.groupby(ch).idxmax().reindex(ROWS)
pd.DataFrame({"max_abs_d": mx.round(3), "feature": arg, "n_sig": tot}).to_csv(OUT / "fig2_body_maxd.csv")

cmap = LinearSegmentedColormap.from_list("n", [(0, "#f4f5f8"), (0.2, "#fbd9b4"), (1, "#a24b08")])
norm = Normalize(0, 10)
cmapD = LinearSegmentedColormap.from_list("d", [(0, "#f4f5f8"), (0.3, "#d9c7e0"), (1, "#5b2a6e")])
normD = Normalize(0.5, 1.0)   # colour starts at 0.5: max of 32 noisy |d| is ~0.5 even without a group difference
fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 8.0))
draw_body(axA, {c: cmap(norm(tot[c])) for c in ROWS}, {c: f"{c}  {tot[c]}/32" for c in ROWS}, {c: tot[c] == 0 for c in ROWS},
          title="a  FDR-significant features (of 32 per angle)", untangle_labels=True, r=R * 0.7,
          swap=[("pelvis_tilt", "hip_rotation_r")])
draw_body(axB, {c: cmapD(normD(mx[c])) for c in ROWS}, {c: f"{c}  {mx[c]:.2f}" for c in ROWS}, {c: tot[c] == 0 for c in ROWS},
          title="b  Largest effect size (of 32 features per angle)", untangle_labels=True, r=R * 0.7,
          swap=[("pelvis_tilt", "hip_rotation_r")])
for ax_, cm_, nm_, ticks, lab in ((axA, cmap, norm, [0, 2, 4, 6, 8, 10], "Number of FDR-significant features"),
                                   (axB, cmapD, normD, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "Largest |d|")):
    ax_.apply_aspect(); bb = ax_.get_position()   # actual body box after equal aspect, so the colour bar sits just under it
    cax = fig.add_axes([bb.x0 + bb.width * 0.2, bb.y0 - 0.045, bb.width * 0.6, 0.018])
    cb = fig.colorbar(ScalarMappable(norm=nm_, cmap=cm_), cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9, length=0)
    cax.set_title(lab, fontsize=9, color=INK, pad=5)
fig.savefig(OUT / "figure2_body_map.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
print(pd.DataFrame({"maxd": mx.round(2), "feat": arg, "n": tot}).sort_values("maxd", ascending=False).head(10).to_string())
