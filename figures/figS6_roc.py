"""Supplementary Figure S6: ROC curves of age + sex and of age + sex + all gait features, internal set (cross-validated)
and external set.
Inputs: output/roc_demo_gait_preds.csv, output/roc_demo_gait.json. Output: output/figureS6_roc.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import json
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
P = pd.read_csv(OUT / "roc_demo_gait_preds.csv")
R = json.loads((OUT / "roc_demo_gait.json").read_text(encoding="utf-8"))
MODELS = [("demo", "#8c8c8c", "Age + sex", 2.4), ("demo_gait", "#C26A1B", "Age + sex + all gait features", 2.8)]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.9))
for ax, s, letter, ttl in [(axes[0], "internal", "a", "Internal set"), (axes[1], "external", "b", "External set")]:
    for k, col, lab, lw in MODELS:
        d = P[(P.set == s) & (P.model == k)]
        assert abs(roc_auc_score(d.y_true, d.prob) - R[s]["auc"][k]) < 1e-9
        f, t, _ = roc_curve(d.y_true, d.prob)
        ax.plot(f, t, color=col, lw=lw, drawstyle="steps-post", label=lab)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", ls="--", lw=1.2)
    ax.set_title(letter, fontsize=15, fontweight="bold", loc="left"); ax.set_title(ttl, fontsize=13, fontweight="bold")
    ax.set_xlabel("1 - Specificity", fontsize=12); ax.set_ylabel("Sensitivity", fontsize=12)
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    ax.tick_params(labelsize=11)
fig.tight_layout(); fig.savefig(OUT / "figureS6_roc.png", dpi=300, facecolor="white"); plt.close(fig)
print("saved")
