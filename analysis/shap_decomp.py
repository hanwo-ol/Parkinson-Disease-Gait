"""Contributions of the 28 joint angles to the PD - HC difference in predicted log-odds from gait (Supplementary Figure S7).
For each angle the linear SHAP values of its 32 features (shap_detail.py) are summed per participant; contribution =
mean(PD) - mean(HC) of that sum, and the contributions of the 28 angles add up to the total. 95% CI: participant bootstrap
stratified by group (B = 2,000), model fixed.
Outputs: output/shap_decomp.csv, output/shap_decomp.json, output/shap_bodies.png (drawn into Supplementary Figure S7)
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from body_map import ROWS, INK, draw_body

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 10})
rng = np.random.default_rng(20261022)
res, summ = {}, {}
for w in ("internal", "external"):
    P = pd.read_csv(OUT / f"shap_phi_{w}.csv", index_col=0)
    y = P.pop("y").to_numpy()
    cols = {c: [f for f in P.columns if f.startswith(c + "_")] for c in ROWS}
    assert sum(map(len, cols.values())) == P.shape[1] == 896 and all(len(v) == 32 for v in cols.values())
    C = pd.DataFrame({c: P[v].sum(axis=1) for c, v in cols.items()})
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = C.iloc[i1].mean() - C.iloc[i0].mean()
    B = pd.DataFrame([C.iloc[rng.choice(i1, len(i1))].mean() - C.iloc[rng.choice(i0, len(i0))].mean() for _ in range(2000)])
    res[w] = pd.DataFrame({"dlogit": d, "lo": B.quantile(0.025), "hi": B.quantile(0.975), "share": d / d.sum()})
    summ[w] = {"n_pd": int(len(i1)), "n_hc": int(len(i0)), "total_gait_dlogit": round(float(d.sum()), 3),
               "n_ci_above_0": int((res[w].lo > 0).sum())}
pd.concat(res, axis=1).round(4).to_csv(OUT / "shap_decomp.csv")
json.dump(summ, open(OUT / "shap_decomp.json", "w"), indent=1)

SMAX = 0.18
cmap = LinearSegmentedColormap.from_list("s", [(0, "#f4f5f8"), (1, "#2f6f8f")])
norm = Normalize(0, SMAX)
fig, axs = plt.subplots(1, 2, figsize=(15, 7.6))
for ax, w, nm in zip(axs, ("internal", "external"), ("Internal set (cross-validated)", "External set (model applied unchanged)")):
    r = res[w]
    draw_body(ax, {c: cmap(norm(max(r.share[c], 0))) for c in ROWS}, {c: f"{c}  {r.share[c] * 100:.0f}%" for c in ROWS},
              {c: r.lo[c] <= 0 for c in ROWS}, open_={c for c in ROWS if r.lo[c] <= 0},
              title=nm)
cax = fig.add_axes([0.33, 0.135, 0.34, 0.018])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 0.05, 0.10, 0.15])
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=9, length=0); cb.ax.set_xticklabels(["0%", "5%", "10%", "15%"])
cax.set_title("Share of the PD − HC difference in predicted log-odds from gait (sum of linear SHAP over the angle's 32 features)\n"
              "Filled: 95% CI > 0; open: CI includes 0", fontsize=9, color=INK, pad=5)
fig.savefig(OUT / "shap_bodies.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
print(json.dumps(summ))
for w in res:
    print(w, (res[w].share * 100).round(1).sort_values(ascending=False).head(5).to_dict())
