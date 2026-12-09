"""Shared body diagram (viewed from behind; subject's right = figure right) for Figure 2 and Figure 5b.
One circle per angle (28); labels in two columns with leader lines. Used for Figure 2 and Supplementary Figure S7.
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

INK, BONE, MUTED = "#1d2433", "#c4cad6", "#6b7385"
ROWS = ["lumbar_extension", "lumbar_bending", "lumbar_rotation"] + \
       [f"{j}_{s}" for j in ["arm_flex", "arm_add", "arm_rot", "elbow_flex", "pro_sup"] for s in "lr"] + \
       ["pelvis_tilt", "pelvis_list", "pelvis_rotation"] + \
       [f"{j}_{s}" for j in ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle"] for s in "lr"]
J = {"head": (0, 9.3), "neck": (0, 8.4), "sh_r": (-1.4, 8.1), "sh_l": (1.4, 8.1), "el_r": (-1.85, 6.2), "el_l": (1.85, 6.2),
     "wr_r": (-2.1, 4.45), "wr_l": (2.1, 4.45), "pel": (0, 4.95), "hip_r": (-0.8, 4.7), "hip_l": (0.8, 4.7),
     "kn_r": (-0.95, 2.55), "kn_l": (0.95, 2.55), "an_r": (-1.0, 0.75), "an_l": (1.0, 0.75), "toe_r": (-1.3, 0.2), "toe_l": (1.3, 0.2)}
BONES = [("head", "neck"), ("neck", "sh_r"), ("neck", "sh_l"), ("sh_r", "el_r"), ("el_r", "wr_r"), ("sh_l", "el_l"), ("el_l", "wr_l"),
         ("neck", "pel"), ("pel", "hip_r"), ("pel", "hip_l"), ("hip_r", "kn_r"), ("kn_r", "an_r"), ("an_r", "toe_r"),
         ("hip_l", "kn_l"), ("kn_l", "an_l"), ("an_l", "toe_l")]
SIDE = {"arm_flex": (-1.45, 8.75), "arm_add": (-2.2, 8.2), "arm_rot": (-1.75, 7.45), "elbow_flex": (-2.0, 6.2), "pro_sup": (-2.3, 5.3),
        "hip_flexion": (-0.95, 5.0), "hip_adduction": (-1.6, 4.45), "hip_rotation": (-0.85, 4.05),
        "knee_angle": (-0.95, 2.55), "ankle_angle": (-1.0, 0.8), "subtalar_angle": (-1.45, 0.2)}
MID = {"lumbar_rotation": 7.65, "lumbar_bending": 7.05, "lumbar_extension": 6.45, "pelvis_rotation": 5.8, "pelvis_list": 5.2, "pelvis_tilt": 4.6}
MID_COL = {"lumbar_rotation": -1, "lumbar_bending": -1, "lumbar_extension": -1, "pelvis_rotation": 1, "pelvis_list": 1, "pelvis_tilt": 1}
COL_X, GAP, R = 2.9, 0.52, 0.36


def pos(c):
    if c in MID:
        return 0.0, MID[c], MID_COL[c]
    x, y = SIDE[c[:-2]]
    return (-x, y, 1) if c[-1] == "r" else (x, y, -1)


def spread(ys, lo=0.0, hi=9.4):
    order = np.argsort(ys)[::-1]; out = np.array(ys, float); prev = hi + GAP
    for i in order:
        out[i] = min(out[i], prev - GAP); prev = out[i]
    if prev < lo:
        out += lo - prev
    return out


def _cross(a, b, c, d):
    o = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def _hits(a, b, ctr, r=R):
    a, b, ctr = map(np.asarray, (a, b, ctr)); t = np.clip(np.dot(ctr - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(a + t * (b - a) - ctr) < r * 1.05


def channels(P, col, r):
    """Midline dots of one column: a free height (channel) for the horizontal run of the leader, clear of the side dots."""
    side = P[(P.col == col) & (P.x * col > 0.4)]
    blocked = [(q.y - r - 0.04, q.y + r + 0.04) for q in side.itertuples()]
    grid = np.round(np.arange(-0.2, 9.6, 0.01), 2); used = []; out = {}
    for c in P[(P.col == col) & (P.index.isin(MID))].sort_values("y", ascending=False).index:
        ok = [g for g in grid if all(not (a <= g <= b) for a, b in blocked) and all(abs(g - u) >= 0.17 for u in used)]
        out[c] = min(ok, key=lambda g: abs(g - P.loc[c, "y"])); used.append(out[c])
    return out


def leader(P, c, col, y, ch, r):
    """Points of one leader line: straight for side dots; for midline dots, out to the channel, across, then to the label."""
    p = P.loc[c]; a = (p.x + col * r * 0.95, p.y); z = (col * COL_X - col * 0.12, y)
    if c not in ch:
        return [a, z]
    return [a, (col * 0.6, ch[c]), (col * (COL_X - 0.5), ch[c]), z]


def untangle(sub, col, slots, allP, ch, r=R):
    """Assign label slots (y) to the dots of one column so that leader lines cross each other and other dots as little as
    possible; starts from the height order and keeps adjacent swaps that lower the count."""
    names = list(sub.index[np.argsort(-sub.y.to_numpy(), kind="stable")]); ys = sorted(slots, reverse=True)

    def cost(order):
        L = [leader(allP, c, col, y, ch, r) for c, y in zip(order, ys)]
        S = [[(l[k], l[k + 1]) for k in range(len(l) - 1)] for l in L]
        n = sum(_cross(*u, *v) for i in range(len(S)) for j in range(i + 1, len(S)) for u in S[i] for v in S[j])
        return n + sum(_hits(*u, (q.x, q.y), r) for i, c in enumerate(order) for u in S[i]
                       for k, q in allP.iterrows() if k != c)

    best = cost(names); improved = True
    while improved:
        improved = False
        for i in range(len(names) - 1):
            trial = names[:]; trial[i], trial[i + 1] = trial[i + 1], trial[i]
            c = cost(trial)
            if c < best:
                names, best, improved = trial, c, True
    return dict(zip(names, ys))


def draw_body(ax, fill, label, muted, open_=None, title=None, fs=9.5, untangle_labels=False, r=R, swap=()):
    """fill/label/muted: dicts over ROWS. open_: angles drawn as open circles (fill shown as outline).
    untangle_labels: midline leaders routed through free heights and labels reordered within each column to reduce
    crossing leader lines. r: dot radius.
    swap: pairs of angles whose label positions are exchanged after untangling."""
    open_ = open_ or set()
    for a, b in BONES:
        ax.plot(*zip(J[a], J[b]), color=BONE, lw=5, solid_capstyle="round", zorder=1)
    ax.add_patch(plt.Circle(J["head"], 0.42, fc="white", ec=BONE, lw=4, zorder=1))
    P = pd.DataFrame([pos(c) for c in ROWS], index=ROWS, columns=["x", "y", "col"])
    for c in ROWS:
        if c in open_:
            ax.add_patch(plt.Circle((P.loc[c, "x"], P.loc[c, "y"]), r, fc="white", ec=fill[c], lw=2.2, zorder=3))
        else:
            ax.add_patch(plt.Circle((P.loc[c, "x"], P.loc[c, "y"]), r, fc=fill[c], ec="white", lw=1.0, zorder=3))
    for col in (-1, 1):
        sub = P[P.col == col]
        slot = dict(zip(sub.index, spread(sub.y.to_numpy())))
        ch = channels(P, col, r) if untangle_labels else {}
        if untangle_labels:
            slot = untangle(sub, col, list(slot.values()), P, ch, r)
        for a, b in swap:
            if a in slot and b in slot:
                slot[a], slot[b] = slot[b], slot[a]
                for m in (a, b):   # a swapped midline leader runs across midway between the two swapped labels
                    if m in ch:
                        ch[m] = (slot[a] + slot[b]) / 2
        for c, p in sub.iterrows():
            yy = slot[c]
            tx = col * COL_X
            ax.plot(*zip(*leader(P, c, col, yy, ch, r)), color="#b0b6c3", lw=0.6, zorder=2, solid_joinstyle="round")
            ax.text(tx, yy, label[c], ha="left" if col > 0 else "right", va="center", fontsize=fs,
                    color=MUTED if muted[c] else INK, zorder=4)
    ax.set_xlim(-6.6, 6.6); ax.set_ylim(-0.4, 10.0); ax.set_aspect("equal"); ax.axis("off")
    ax.text(-6.4, 9.95, "← subject's left", fontsize=8.5, color=MUTED, va="top")
    ax.text(6.4, 9.95, "subject's right →", fontsize=8.5, color=MUTED, ha="right", va="top")
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=INK, loc="left", pad=2)
