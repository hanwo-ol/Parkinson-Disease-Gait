"""Supplementary Figures S1 and S2, from one control participant and stride of the internal set
(analysis_sets/figure_example.json; stride 1).
S1: the 28 joint angles over one stride (4 x 7 panels). Each angle uses the window of the feature extraction: left angles
the leading (left) cycle, right angles the paired opposite-leg cycle, pelvis and trunk angles the leading cycle; dashed
line = toe-off of that cycle.
S2: how the 32 features of one angle (arm_rot_l) come from one stride: angle over the stride (17); velocity, acceleration
and jerk (6); spectrum and autocorrelation (5); phase portrait (4).
Outputs: output/figureS1_angles.png, output/figureS2_features.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.fft import rfft, rfftfreq

import json
_EX = json.loads(FIGURE_EXAMPLE_JSON.read_text(encoding="utf-8"))
SUBJ, TRIAL = _EX["subject"], _EX["trial"]
INK, MUTED, GRID, ACC, BLUE = "#1d2433", "#5b6478", "#e3e6ec", "#c26a1b", "#2f6f8f"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#b9bfcc"})


def read_mot(p):
    lines = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


mot = read_mot(MOTION_ROOT / {"UUH": "UUH", "UNI": "UNI"}.get(SUBJ[:3], "JBUH") / SUBJ / f"{TRIAL}.mot")
st = pd.read_csv(STRIDE_SERIES_INTERNAL)
s = st[(st.subject == SUBJ) & (st.trial == TRIAL)].sort_values("stride_index").iloc[0]
lead = s.leading_side.lower()


def window(col):
    """(time, angle, toe-off time, t_start, t_end) of the cycle the extraction uses for this angle."""
    contra = col[-2:] in ("_l", "_r") and col[-1] != lead
    t0, t1, sw = (s.contra_t_start, s.contra_t_end, s.contra_swing_time_s) if contra else (s.t_start, s.t_end, s.swing_time_s)
    w = mot[(mot.time >= t0) & (mot.time <= t1)]
    return w.time.to_numpy(), w[col].to_numpy(), t1 - sw, t0, t1


UP = ["arm_flex", "arm_add", "arm_rot", "elbow_flex", "pro_sup"]
LO = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle"]
GRIDPOS = {}
for k, j in enumerate(UP):
    GRIDPOS[f"{j}_l"], GRIDPOS[f"{j}_r"] = (0, k), (1, k)
for k, j in enumerate(LO):
    GRIDPOS[f"{j}_l"], GRIDPOS[f"{j}_r"] = (2, k), (3, k)
GRIDPOS.update({"lumbar_extension": (0, 5), "lumbar_bending": (1, 5), "lumbar_rotation": (0, 6), "pelvis_tilt": (1, 6),
                "pelvis_list": (2, 6), "pelvis_rotation": (3, 6)})
assert len(GRIDPOS) == 28 and len(set(GRIDPOS.values())) == 28

# ---------------------------------------------------------------- S-a: 28 angles, 4 x 7
fig, axs = plt.subplots(4, 7, figsize=(15, 7.6), sharex=True)
for col, (r, c) in GRIDPOS.items():
    ax = axs[r, c]
    t, y, to, t0, t1 = window(col)
    x = (t - t0) / (t1 - t0) * 100
    ax.axvline((to - t0) / (t1 - t0) * 100, color=MUTED, lw=0.8, ls="--")
    ax.plot(x, y, color=INK, lw=1.6)
    ax.set_title(col, fontsize=9.5, color=INK, pad=3)
    ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=8, length=2)
    if c == 0:
        ax.set_ylabel("Angle (°)", fontsize=8.5)
    if r == 3:
        ax.set_xlabel("Gait cycle (%)", fontsize=8.5)
fig.tight_layout(h_pad=0.9, w_pad=0.6)
fig.savefig(OUT / "figureS1_angles.png", dpi=300, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- S-b: 32 features of arm_rot_l from one stride, 4 graphs
COL = "arm_rot_l"
t, y, to, t0, t1 = window(COL)
N = len(y); dt = np.mean(np.diff(t)); x = (t - t0) / (t1 - t0) * 100; xto = (to - t0) / (t1 - t0) * 100
vel = np.gradient(y, dt); acc = np.gradient(vel, dt); jerk = np.gradient(acc, dt)

fig = plt.figure(figsize=(15, 4.0))
outer = fig.add_gridspec(1, 4, wspace=0.32, left=0.045, right=0.99, top=0.83, bottom=0.12)


def head(spec, k, title, n):
    bb = spec.get_position(fig)
    fig.text(bb.x0 - 0.02, 0.9, f"{k}", fontsize=13, fontweight="bold", va="bottom")
    fig.text(bb.x0 - 0.005, 0.9, f"{title} ({n})", fontsize=10.5, fontweight="bold", va="bottom")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=8, length=2)


# (1) angle over the stride: amplitude 6, phase-specific 8, timing 3
ax = fig.add_subplot(outer[0]); head(outer[0], "a", "Angle", 17); style(ax)
ax.axvspan(0, xto, color=BLUE, alpha=0.07, lw=0); ax.axvspan(xto, 100, color=ACC, alpha=0.07, lw=0)
ax.text(xto / 2, 1.01, "stance", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=BLUE)
ax.text((xto + 100) / 2, 1.01, "swing", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=ACC)
ax.plot(x, y, color=INK, lw=1.8)
ax.axhline(y.mean(), color=MUTED, ls="--", lw=1); ax.text(1, y.mean(), " mean", va="bottom", fontsize=8, color=MUTED)
imx, imn = int(np.argmax(y)), int(np.argmin(y))
ax.plot(x[imx], y[imx], "o", color=INK, ms=4); ax.plot(x[imn], y[imn], "o", color=INK, ms=4)
ax.annotate("", xy=(98, y.max()), xytext=(98, y.min()), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
ax.text(96.5, y.max(), "ROM", ha="right", va="top", fontsize=8)
ax.annotate("time to max", xy=(x[imx], y[imx]), xytext=(x[imx], y.max() + 0.12 * np.ptp(y)), ha="center", fontsize=8,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
ax.annotate("time to min", xy=(x[imn], y[imn]), xytext=(x[imn], y.min() - 0.2 * np.ptp(y)), ha="center", fontsize=8,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
ax.set_ylim(y.min() - 0.3 * np.ptp(y), y.max() + 0.25 * np.ptp(y)); ax.set_xlim(0, 100)
ax.set_xlabel("Gait cycle (%)", fontsize=8.5); ax.set_ylabel("arm_rot_l (°)", fontsize=8.5)

# (2) derivatives: velocity 2, acceleration 1, jerk 2, extrema 1
sub = outer[1].subgridspec(3, 1, hspace=0.15)
head(outer[1], "b", "Derivatives", 6)
for k, (v, lab, col_) in enumerate(((vel, "velocity (°/s)", INK), (acc, "acceleration (°/s²)", INK), (jerk, "jerk (°/s³)", INK))):
    ax = fig.add_subplot(sub[k]); style(ax)
    ax.axhline(0, color="#b9bfcc", lw=0.7)
    ax.plot(x, v, color=col_, lw=1.4); ax.set_xlim(0, 100)
    ax.set_ylabel(lab, fontsize=7.5)
    if k == 0:
        zc = np.where(np.diff(np.sign(vel)))[0]
        ax.plot(x[zc], np.zeros(len(zc)), "o", ms=3.5, color=ACC, zorder=4)
        ax.plot(x[np.argmax(vel)], vel.max(), "^", ms=4, color=INK)
    if k == 1:
        ax.plot(x[np.argmax(acc)], acc.max(), "^", ms=4, color=INK)
    if k < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Gait cycle (%)", fontsize=8.5)

# (3) spectrum (4) + autocorrelation (1)
sub = outer[2].subgridspec(2, 1, hspace=0.55)
head(outer[2], "c", "Spectrum and autocorrelation", 5)
ax = fig.add_subplot(sub[0]); style(ax)
power = np.abs(rfft(y)) ** 2; f = rfftfreq(N, dt)
k_ = np.arange(1, min(len(power), 9))
ax.bar(f[k_], power[k_], width=(f[1] - f[0]) * 0.7, color=[INK if k % 2 else ACC for k in k_])
ax.set_yscale("log"); ax.set_xlabel("Frequency (Hz)", fontsize=8); ax.set_ylabel("power", fontsize=8)
ax.text(0.98, 0.95, "odd harmonics", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK)
ax.text(0.98, 0.78, "even harmonics", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=ACC)
ax = fig.add_subplot(sub[1]); style(ax)
yc = y - y.mean(); ac = np.correlate(yc, yc, mode="full")[N - 1:]; ac /= ac[0]
lag = np.arange(N) / N * 100
ax.plot(lag, ac, color=INK, lw=1.4); ax.axhline(0, color="#b9bfcc", lw=0.7)
ax.plot(lag[N // 2], ac[N // 2], "o", color=ACC, ms=4); ax.axvline(50, color=ACC, lw=0.8, ls="--")
ax.set_xlim(0, 100); ax.set_xlabel("Lag (% of stride)", fontsize=8); ax.set_ylabel("autocorr.", fontsize=8)

# (4) phase plot: orbit area, eccentricity, asymmetry + lyap_r
ax = fig.add_subplot(outer[3]); head(outer[3], "d", "Phase plot", 4); style(ax)
y_c, v_c = y - y.mean(), vel - vel.mean(); h = N // 2
ax.plot(y_c[:h + 1], v_c[:h + 1], color=INK, lw=1.6, label="first half")
ax.plot(y_c[h:], v_c[h:], color=ACC, lw=1.6, label="second half")
ev, evec = np.linalg.eigh(np.cov(y_c, v_c))
ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(ev[1]), 2 * np.sqrt(ev[0]), angle=ang, fc=BLUE, alpha=0.12, ec=BLUE, lw=1))
ax.set_xlabel("arm_rot_l − mean (°)", fontsize=8.5); ax.set_ylabel("velocity − mean (°/s)", fontsize=8.5)
ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)

fig.savefig(OUT / "figureS2_features.png", dpi=300, facecolor="white")
plt.close(fig)
print("saved")
