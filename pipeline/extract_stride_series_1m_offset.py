"""Stride segmentation from the OpenCap marker trajectories (.trc).

Heel strikes and toe-off proxies are detected for each leg; a stride is one heel strike to the next of the leg
that touches down first in the trial (fixed per trial). Each stride also carries the opposite leg's own next
complete cycle (contra window). Strides are kept within the analysed walkway section, which starts
`trial_protocol.crop_start_offset_m` (1 m) after the start of the recording; definitions in STRIDE_DEFINITION.md.
  Input:  <out_root>/data_prep/cleaned_clinical_crf.csv (stage0)
  Output: <out_root>/gait_stride_series.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from pipeline.config.config_manager import ConfigManager
from pipeline.mocap_io import (
    load_all_active_trials_with_toe,
    estimate_floor_y_stance,
    smooth,
    trial_axes,
    project_horizontal,
)


def extract_stride_series(trial_data, gait_cfg, crop_distance_m, start_offset_m):
    min_dist_sec = gait_cfg["min_dist_sec"]
    prom_ratio = gait_cfg["prom_ratio"]
    min_prom_m = gait_cfg["min_prom_m"]
    sl_lo, sl_hi = gait_cfg["stride_length_bounds_m"]
    st_lo, st_hi = gait_cfg["stride_time_bounds_s"]
    sw_max = gait_cfg["step_width_max_m"]
    swing_lo, swing_hi = gait_cfg["swing_time_bounds_s"]
    clr_lo, clr_hi = gait_cfg["toe_clearance_bounds_m"]

    df = trial_data["df"]
    rate = trial_data["rate"]
    dt = 1.0 / rate
    time = df["Time"].to_numpy(float)

    midhip_xyz = df[[f"{trial_data['midhip']}_X", f"{trial_data['midhip']}_Y", f"{trial_data['midhip']}_Z"]].to_numpy(float)
    L_heel_xyz = df[[f"{trial_data['L_calc']}_X", f"{trial_data['L_calc']}_Y", f"{trial_data['L_calc']}_Z"]].to_numpy(float)
    R_heel_xyz = df[[f"{trial_data['R_calc']}_X", f"{trial_data['R_calc']}_Y", f"{trial_data['R_calc']}_Z"]].to_numpy(float)
    L_toe_xyz = df[[f"{trial_data['L_toe']}_X", f"{trial_data['L_toe']}_Y", f"{trial_data['L_toe']}_Z"]].to_numpy(float)
    R_toe_xyz = df[[f"{trial_data['R_toe']}_X", f"{trial_data['R_toe']}_Y", f"{trial_data['R_toe']}_Z"]].to_numpy(float)

    floor_y = estimate_floor_y_stance(
        np.vstack([L_heel_xyz, R_heel_xyz]),
        np.vstack([L_toe_xyz, R_toe_xyz]),
        rate
    )

    forward_axis, lateral_axis = trial_axes(midhip_xyz)
    pelvis_f = project_horizontal(midhip_xyz, forward_axis)
    p_start = float(np.nanmedian(pelvis_f[:5]))

    # --- only these two blocks differ from extract_stride_series.py ---
    start_target_idx = np.where(pelvis_f >= p_start + start_offset_m)[0]
    if start_offset_m > 0 and len(start_target_idx) == 0:
        return []
    t_start = float(time[int(start_target_idx[0])]) if len(start_target_idx) > 0 else float(time[0])

    end_target_idx = np.where(pelvis_f >= p_start + start_offset_m + crop_distance_m)[0]
    t_end = float(time[int(end_target_idx[0])]) if len(end_target_idx) > 0 else float(time[-1])
    # --- end of divergence ---

    L_f = project_horizontal(L_heel_xyz, forward_axis) - pelvis_f
    R_f = project_horizontal(R_heel_xyz, forward_axis) - pelvis_f
    L_f_s = smooth(L_f, 0.08, rate)
    R_f_s = smooth(R_f, 0.08, rate)

    min_dist = max(5, int(round(min_dist_sec / dt)))
    L_pv = max(min_prom_m, prom_ratio * (np.nanpercentile(L_f_s, 95) - np.nanpercentile(L_f_s, 5)))
    R_pv = max(min_prom_m, prom_ratio * (np.nanpercentile(R_f_s, 95) - np.nanpercentile(R_f_s, 5)))

    L_hs_all, _ = find_peaks(L_f_s, distance=min_dist, prominence=L_pv)
    R_hs_all, _ = find_peaks(R_f_s, distance=min_dist, prominence=R_pv)
    L_to_all, _ = find_peaks(-L_f_s, distance=min_dist, prominence=L_pv * 0.5)
    R_to_all, _ = find_peaks(-R_f_s, distance=min_dist, prominence=R_pv * 0.5)

    L_hs_times = time[L_hs_all]
    R_hs_times = time[R_hs_all]
    L_hs_win = [t for t in L_hs_times if t_start <= t <= t_end]
    R_hs_win = [t for t in R_hs_times if t_start <= t <= t_end]

    post = []
    pL = [t for t in L_hs_times if t > t_end]
    pR = [t for t in R_hs_times if t > t_end]
    if pL: post.append((pL[0], "L"))
    if pR: post.append((pR[0], "R"))
    if post:
        nt, ns = min(post, key=lambda x: x[0])
        if ns == "L": L_hs_win.append(nt)
        else: R_hs_win.append(nt)

    all_hs = sorted(
        [(t, "L", np.argmin(np.abs(time - t))) for t in L_hs_win] +
        [(t, "R", np.argmin(np.abs(time - t))) for t in R_hs_win],
        key=lambda x: x[0]
    )
    all_to = sorted(
        [(t, "L", np.argmin(np.abs(time - t))) for t in time[L_to_all] if t_start <= t <= t_end] +
        [(t, "R", np.argmin(np.abs(time - t))) for t in time[R_to_all] if t_start <= t <= t_end],
        key=lambda x: x[0]
    )

    if len(all_hs) < 3:
        return []

    heel_f = {"L": project_horizontal(L_heel_xyz, forward_axis), "R": project_horizontal(R_heel_xyz, forward_axis)}
    heel_lat = {"L": project_horizontal(L_heel_xyz, lateral_axis), "R": project_horizontal(R_heel_xyz, lateral_axis)}

    steps = []
    for prev, curr in zip(all_hs, all_hs[1:]):
        pt, ps, pi = prev
        ct, cs, ci = curr
        if ps != cs:
            sl = abs(heel_f[cs][ci] - heel_f[ps][pi])
            sw = abs(heel_lat[cs][ci] - heel_lat[ps][pi])
            st = ct - pt
            if sl_lo <= sl <= sl_hi and st_lo <= st <= st_hi and sw <= sw_max:
                steps.append({"time": ct, "side": cs, "length": sl, "width": sw})

    to_idx_dict = {"L": [int(idx) for _, s, idx in all_to if s == "L"], "R": [int(idx) for _, s, idx in all_to if s == "R"]}
    hs_idx_dict = {"L": [int(idx) for _, s, idx in all_hs if s == "L"], "R": [int(idx) for _, s, idx in all_hs if s == "R"]}
    toe_y_dict = {"L": L_toe_xyz[:, 1], "R": R_toe_xyz[:, 1]}

    swing_events = []
    for side in ["L", "R"]:
        hs_idxs = np.array(hs_idx_dict[side])
        toe_y = toe_y_dict[side]
        for to_idx in to_idx_dict[side]:
            nxt = hs_idxs[hs_idxs > to_idx]
            if len(nxt) == 0:
                continue
            hi = int(nxt[0])
            sd = float(time[hi] - time[to_idx])
            if not (swing_lo <= sd <= swing_hi):
                continue
            sw = max(1, int(round(0.2 * (hi - to_idx))))
            ew = max(2, int(round(0.8 * (hi - to_idx))))
            cl = np.nan
            if ew > sw:
                c = float(np.nanmin(toe_y[to_idx + sw: to_idx + ew] - floor_y))
                if clr_lo <= c <= clr_hi:
                    cl = c
            swing_events.append({"to_time": float(time[to_idx]), "swing": sd, "clearance": cl, "side": side})

    def _swing_and_clearance(side, w0, w2):
        se = [e for e in swing_events if e["side"] == side and w0 <= e["to_time"] <= w2]
        swt = float(np.nanmean([e["swing"] for e in se])) if se else np.nan
        clr = float(np.nanmean([e["clearance"] for e in se if not np.isnan(e["clearance"])])) if se else np.nan
        return swt, clr

    ref_side = all_hs[0][1]
    opp_side = "L" if ref_side == "R" else "R"

    stride_rows = []
    stride_index = 0
    for i in range(len(all_hs) - 2):
        t0, s0, _ = all_hs[i]
        t2, s2, _ = all_hs[i + 2]
        if s0 != s2 or s0 != ref_side:
            continue
        contra_candidates = [t for t, s, _ in all_hs if s == opp_side and t0 < t < t2]
        if not contra_candidates:
            continue
        c0 = contra_candidates[0]
        contra_after = [t for t, s, _ in all_hs if s == opp_side and t > c0]
        if not contra_after:
            continue
        c2 = contra_after[0]
        ipsi_dur = t2 - t0
        contra_dur = c2 - c0
        if not (0.5 * ipsi_dur <= contra_dur <= 2.0 * ipsi_dur):
            continue

        stride_index += 1
        ss = [s for s in steps if t0 <= s["time"] <= t2]
        if not ss:
            continue
        sl_m = float(np.mean([s["length"] for s in ss]))
        sw_m = float(np.mean([s["width"] for s in ss]))
        swt, clr = _swing_and_clearance(ref_side, t0, t2)
        swt_c, clr_c = _swing_and_clearance(opp_side, c0, c2)
        stride_rows.append({
            "stride_index": stride_index,
            "leading_side": ref_side,
            "t_start": round(float(t0), 5),
            "t_end": round(float(t2), 5),
            "stride_length_m": round(sl_m, 5),
            "stride_time_s": round(float(t2 - t0), 5),
            "step_width_m": round(sw_m, 5),
            "swing_time_s": round(swt, 5) if not np.isnan(swt) else np.nan,
            "toe_clearance_m": round(clr, 5) if not np.isnan(clr) else np.nan,
            "contra_t_start": round(float(c0), 5),
            "contra_t_end": round(float(c2), 5),
            "contra_stride_time_s": round(float(c2 - c0), 5),
            "contra_swing_time_s": round(swt_c, 5) if not np.isnan(swt_c) else np.nan,
            "contra_toe_clearance_m": round(clr_c, 5) if not np.isnan(clr_c) else np.nan,
        })
    return stride_rows


def run(config_manager):
    print("=" * 70)
    print("STEP 2 (1m-offset variant): extract_stride_series_1m_offset.py")
    print("=" * 70)
    cfg = config_manager.config
    gait_cfg = cfg["gait_event_detection"]
    crop_distance_m = cfg["trial_protocol"]["crop_distance_m"]
    start_offset_m = cfg["trial_protocol"].get("crop_start_offset_m", 0.0)
    print(f"crop_distance_m={crop_distance_m}  crop_start_offset_m={start_offset_m}")

    trials = load_all_active_trials_with_toe(config_manager)
    print(f"Loaded {len(trials)} trials")

    all_rows, skipped = [], 0
    for t in trials:
        rows = extract_stride_series(t, gait_cfg, crop_distance_m, start_offset_m)
        if not rows:
            skipped += 1
            continue
        for r in rows:
            r["subject"] = t["subject"]
            r["trial"] = t["trial"]
        all_rows.extend(rows)

    if not all_rows:
        print("ERROR: No stride data extracted.")
        return None

    df = pd.DataFrame(all_rows)[
        ["subject", "trial", "stride_index", "leading_side", "t_start", "t_end",
         "stride_length_m", "stride_time_s", "step_width_m", "swing_time_s", "toe_clearance_m",
         "contra_t_start", "contra_t_end", "contra_stride_time_s",
         "contra_swing_time_s", "contra_toe_clearance_m"]
    ]
    out = Path(cfg["paths"]["out_root"]) / "gait_stride_series.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    n_tr = df.groupby(["subject", "trial"]).ngroups
    n_st = len(df)
    print(f"Saved: {out}")
    print(f"  Trials: {n_tr}  (skipped: {skipped})")
    print(f"  Strides: {n_st}")
    return df


if __name__ == "__main__":
    import sys
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "config" / "config_1m_offset.json")
    cm = ConfigManager(cfg_path)
    run(cm)
