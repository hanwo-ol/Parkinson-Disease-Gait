"""Figure 3: group-mean upper-arm posture (HC and PD overlaid on one OpenSim body; orthographic, same scale in all panels).
a front and b left side, pooled mean elbow flexion; c top view with the elbow fixed at 90 deg (for display only).
Inputs: output/posture/ (posture_groupmean.py, posture_median_shoulder.py). Output: output/figure3_arm_posture.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import render_pose as R

PPM = 1300 / (2 * 0.56)   # pixels per metre


def shot(elbow, center, pos, up, size, arm_filter=None):
    hc, pd_ = R.place(R.pose("HC", "mean", elbow)), R.place(R.pose("PD", "mean", elbow))
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    for name, g in hc:
        if not R.is_arm(name):
            pl.add_mesh(g, color=R.BODY_COL, smooth_shading=True, specular=0.1)
    for parts, col in ((hc, R.HC_COL), (pd_, R.PD_COL)):
        for name, g in parts:
            if R.is_arm(name) and (arm_filter is None or name.endswith(arm_filter)):
                pl.add_mesh(g, color=col, smooth_shading=True, specular=0.1)
    c = np.array(center, float)
    pl.camera.focal_point = c; pl.camera.position = c + np.array(pos, float); pl.camera.up = up
    pl.enable_parallel_projection(); pl.camera.parallel_scale = size[1] / 2 / PPM
    a = pl.screenshot(None, return_img=True); pl.close()
    m = (a < 245).any(2); ys, xs = np.where(m); p = 25
    return a[max(ys.min() - p, 0):ys.max() + p, max(xs.min() - p, 0):xs.max() + p]


A = shot("actual", (0, 1.13, 0), (3, 0, 0), (0, 1, 0), (1300, 1300))
B = shot("actual", (0.08, 1.13, 0), (0, 0, -3), (0, 1, 0), (1100, 1300), "_l")
C = shot("90", (0.17, 1.25, 0), (0, 3, 0), (1, 0, 0), (1300, 1000))
H = max(i.shape[0] for i in (A, B, C))
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "text.color": "#1d2433"})
W = [i.shape[1] for i in (A, B, C)]
fig, axs = plt.subplots(1, 3, figsize=(11, 11 * H / sum(W) + 0.9), gridspec_kw={"width_ratios": W})
for ax, im, t in zip(axs, (A, B, C), ("a  Front", "b  Side, left arm", "c  Top, elbow 90°")):
    ax.imshow(im); ax.set_xlim(0, im.shape[1]); ax.set_ylim(H, 0) ; ax.axis("off")
    ax.set_title(t, loc="left", fontweight="bold", fontsize=12)
axs[0].text(0.02, 0.02, "R", transform=axs[0].transAxes, color="#5b6478"); axs[0].text(0.94, 0.02, "L", transform=axs[0].transAxes, color="#5b6478")
axs[2].text(0.02, 0.45, "L", transform=axs[2].transAxes, color="#5b6478"); axs[2].text(0.94, 0.45, "R", transform=axs[2].transAxes, color="#5b6478")
fig.legend(handles=[Patch(color=R.HC_COL, label="HC"), Patch(color=R.PD_COL, label="PD")], loc="lower center", ncol=2, frameon=False, fontsize=12)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.06, wspace=0.03)
fig.savefig(R.OUT / "figure3_arm_posture.png", dpi=300, facecolor="white")
print("ok")
