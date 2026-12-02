"""Figure 4: gait-cycle curves of the 14 joint angles with at least one significant feature (internal set), 5 x 3 panels.
Strides of the primary analysis (selected trial, stride_index <= 2); strides with |angle| > 90 deg excluded per angle.
Participant curve = mean of that participant's strides; group mean +- 95% CI of participant curves. Each angle is drawn
over the cycle of its own side (left angles: left-foot cycle, right angles: right-foot cycle), pelvis and trunk angles over
the left-foot cycle. Panel subtitle: number of significant features of 32.
Output: output/figure4_rotation_curves.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PDC, HCC, INK, MUTED, GRID = "#c26a1b", "#2f6f8f", "#1d2433", "#5b6478", "#e3e6ec"
plt.rcParams.update({"font.family": "Arial", "axes.unicode_minus": False, "font.size": 9.5, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#b9bfcc",
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- significant features per angle and external replication
pl = pd.read_csv(OUT / "pooled_feature_lmm_fdr.csv").set_index("Feature")
card = pd.read_csv(OUT / "sig42_cards.csv").set_index("Feature")


def channel_of(f):
    side = f[len(pl.Joint[f]) + 1:].split("_")[0]
    return f"{pl.Joint[f]}_{side}" if side in ("l", "r") else pl.Joint[f]


sig = pl.index[pl.FDR_sig_pooled_Q05]
assert len(sig) == 42 and set(sig) <= set(card.index)
S = pd.DataFrame({"ch": [channel_of(f) for f in sig], "rep": card.loc[sig, "replicated"].astype(bool).to_numpy()}, index=sig)
cnt = S.groupby("ch").agg(n=("rep", "size"), rep=("rep", "sum")).sort_values(["n", "rep"], ascending=False)
CH = list(cnt.index)
assert len(CH) == 14

# ---- strides (internal set)
clin = pd.read_csv(CLINICAL_INTERNAL).set_index("subject").group
st = pd.read_csv(STRIDE_SERIES_INTERNAL)
st = st[st.subject.isin(clin.index) & (st.stride_index <= 2)]

# strides of the primary analysis (selected trial, stride_index <= 2)
import sys as _sys
from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV
_k = load_feature_clinical_pair(TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV)[0][["subject", "trial", "stride_index"]]
st = st.merge(_k, on=["subject", "trial", "stride_index"], how="inner")
assert len(st) == 207
G = np.linspace(0, 100, 101)


def site_dir(s):
    return MOTION_ROOT / ("UUH" if s.startswith("UUH") else "UNI" if s.startswith("UNI") else "JBUH") / s


def read_mot(p):
    lines = p.read_text(encoding="latin-1").splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "endheader")
    return pd.read_csv(p, sep=r"\s+", skiprows=i + 1, encoding="latin-1").apply(pd.to_numeric, errors="coerce")


def window(r, c):
    side = c[-1] if c[-2:] in ("_l", "_r") else "l"
    if side == r.leading_side.lower():
        return r.t_start, r.t_end
    return r.contra_t_start, r.contra_t_end


strides = {c: {"Parkinson": [], "Control": []} for c in CH}
subj = {}
for (s, tr), g in st.groupby(["subject", "trial"]):
    p = site_dir(s) / f"{tr}.mot"
    if not p.exists():
        continue
    m = read_mot(p)
    for _, r in g.iterrows():
        for c in CH:
            t0, t1 = window(r, c)
            if not (np.isfinite(t0) and np.isfinite(t1)):
                continue
            w = m[(m.time >= t0) & (m.time <= t1)]
            if len(w) < 10:
                continue
            v = (w[c].to_numpy() + 180) % 360 - 180
            if np.abs(v).max() > 90:
                continue
            y = np.interp(G, (w.time - t0) / (t1 - t0) * 100, v)
            strides[c][clin[s]].append(y); subj.setdefault((s, c), []).append(y)

# panel order: number of significant features, ties by name
CH_INT = list(cnt.reset_index().sort_values(["n", "ch"], ascending=[False, True]).ch)
for show_strides, show_rep, CH, out_name in ((False, False, CH_INT, "figure4_rotation_curves.png"),):
    fig, axs = plt.subplots(5, 3, figsize=(12, 15))
    for ax, c in zip(axs.flat, CH):
        for grp, col in (("Control", HCC), ("Parkinson", PDC)):
            for y in (strides[c][grp] if show_strides else []):
                ax.plot(G, y, color=col, lw=0.35, alpha=0.08, zorder=1)
        for grp, col in (("Control", HCC), ("Parkinson", PDC)):
            Y = np.array([np.mean(v, axis=0) for (s, cc), v in subj.items() if cc == c and clin[s] == grp])
            mu, se = Y.mean(0), Y.std(0, ddof=1) / np.sqrt(len(Y))
            ax.fill_between(G, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.3, lw=0, zorder=2)
            ax.plot(G, mu, color=col, lw=2.2, zorder=3)
        n, rep = int(cnt.loc[c, "n"]), int(cnt.loc[c, "rep"])
        ax.set_title(c, loc="left", fontsize=10.5, fontweight="bold", pad=14)
        sub = f"FDR-significant {n}/32 · replicated {rep}/{n}" if show_rep else f"FDR-significant {n}/32"
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=(INK if rep else MUTED) if show_rep else INK, va="bottom")
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.5, length=2)
    for ax in axs[:, 0]:
        ax.set_ylabel("Angle (°)")
    for ax in list(axs[-1, :2]) + [axs[3, 2]]:   # the last panel of column 3 is the legend
        ax.set_xlabel("Gait cycle (%)")
    leg = axs.flat[-1]; leg.axis("off")
    handles = [Line2D([], [], color=PDC, lw=0.8, alpha=0.5, label="PD, single strides"),
               Line2D([], [], color=HCC, lw=0.8, alpha=0.5, label="HC, single strides")] if show_strides else []
    leg.legend(handles=handles + [Line2D([], [], color=PDC, lw=2.2, label="PD, mean ± 95% CI"),
                                  Line2D([], [], color=HCC, lw=2.2, label="HC, mean ± 95% CI")],
               frameon=False, loc="center left", fontsize=9.5)
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    fig.savefig(OUT / out_name, dpi=300, facecolor="white"); plt.close(fig)
print(cnt.to_string())
print({c: (len(strides[c]["Parkinson"]), len(strides[c]["Control"])) for c in CH})
