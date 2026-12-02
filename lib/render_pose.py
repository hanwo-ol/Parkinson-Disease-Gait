"""Off-screen render of HC and PD upper-arm posture on one OpenSim model (LaiUhlrich2022, one scaled copy for both groups).

Pose: every coordinate is the common body (pooled mean of all participants, from the *_median_shoulder_posture.mot base), and only
the shoulder coordinates (arm_flex, arm_add, arm_rot; left and right) differ between HC and PD:
  mean   = group mean over participants (*_mean_posture.mot)
  median = participant closest to the group median of the L+R arm_rot mean (*_median_shoulder_posture.mot)
elbow: "actual" = pooled mean elbow flexion; "90" = elbow flexion fixed at 90 deg (visualization only).

Geometry and transforms come from the model; the camera is orthographic (no perspective). Output: output/<set>_<elbow>_<view>.png
Run with the venv of this folder: .venv\\Scripts\\python render_pose.py
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyopensim as osim
import pyvista as pv

MODEL = MODEL  # [paths.py]
GEOM = GEOM  # [paths.py]
SHOULDER = ["arm_flex_l", "arm_add_l", "arm_rot_l", "arm_flex_r", "arm_add_r", "arm_rot_r"]
ARM_BODIES = ("humerus", "ulna", "radius", "hand")
HC_COL, PD_COL, BODY_COL = "#2f6f8f", "#c26a1b", "#c9ced6"


def read_row(name):
    L = (POSTURE_DIR / name).read_text(encoding="latin-1").splitlines()
    i = L.index("endheader")
    return pd.Series(L[i + 2].split("\t")[1:], index=L[i + 1].split("\t")[1:], dtype=float)


def pose(group, kind, elbow):
    p = read_row(f"{group}_median_shoulder_posture.mot").copy()
    if kind == "mean":
        p[SHOULDER] = read_row(f"{group}_mean_posture.mot")[SHOULDER]
    if elbow == "90":
        p[["elbow_flex_l", "elbow_flex_r"]] = 90.0
    return p


def mat4(T):
    R, t = T.R(), T.p()
    M = np.eye(4)
    for i in range(3):
        for j in range(3):
            M[i, j] = R.get(i, j) if hasattr(R, "get") else R.asMat33().get(i, j)
        M[i, 3] = t.get(i)
    return M


model = osim.Model(str(MODEL))
state = model.initSystem()
coords = {c.getName(): c for c in (model.getCoordinateSet().get(i) for i in range(model.getCoordinateSet().getSize()))}


def meshes():
    out = []
    for comp in model.getComponentsList():
        if comp.getConcreteClassName() == "Mesh":
            m = osim.simulation.Mesh.safeDownCast(comp) if hasattr(osim, "simulation") and hasattr(osim.simulation, "Mesh") else osim.Mesh.safeDownCast(comp)
            out.append(m)
    return out


MESHES = meshes()
CACHE = {}


def place(p):
    """Set the pose and return [(body name, world-space PolyData)]."""
    for c, co in coords.items():
        base = c.replace("_beta", "")
        if base not in p.index:
            continue
        v = float(p[base])
        co.setValue(state, v if co.getMotionType() == 2 else np.deg2rad(v), False)
    model.realizePosition(state)
    res = []
    for m in MESHES:
        f = m.get_mesh_file()
        if f not in CACHE:
            CACHE[f] = pv.read(str(GEOM / f))
        sc = m.get_scale_factors()
        g = CACHE[f].copy()
        g.points = g.points * np.array([sc.get(0), sc.get(1), sc.get(2)])
        fr = m.getFrame()
        res.append((fr.findBaseFrame().getName(), g.transform(mat4(fr.getTransformInGround(state)), inplace=False)))
    return res


def is_arm(name):
    return name.startswith(ARM_BODIES) or any(k in name for k in ARM_BODIES)


VIEWS = {"front": ((1, 0, 0), (0, 1, 0)), "top": ((0, 1, 0), (1, 0, 0))}


def render(kind, elbow, view):
    hc, pd_ = place(pose("HC", kind, elbow)), place(pose("PD", kind, elbow))
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1200))
    pl.set_background("white")
    for name, g in hc:
        if not is_arm(name):
            pl.add_mesh(g, color=BODY_COL, smooth_shading=True, specular=0.1)
    for parts, col in ((hc, HC_COL), (pd_, PD_COL)):
        for name, g in parts:
            if is_arm(name):
                pl.add_mesh(g, color=col, smooth_shading=True, specular=0.1)
    d, up = VIEWS[view]
    c = np.array([0.0, 1.25, 0.0])
    pl.camera.focal_point = c
    pl.camera.position = c + 3 * np.array(d)
    pl.camera.up = up
    pl.enable_parallel_projection()
    pl.camera.parallel_scale = 0.42
    f = OUT / f"{kind}_{elbow}_{view}.png"
    pl.screenshot(str(f)); pl.close()
    return f


if __name__ == "__main__":
    names = sorted({m.getFrame().findBaseFrame().getName() for m in MESHES})
    print(len(MESHES), "meshes; bodies:", names)
    for kind in ("mean", "median"):
        for elbow in ("actual", "90"):
            for view in VIEWS:
                print(render(kind, elbow, view).name)
