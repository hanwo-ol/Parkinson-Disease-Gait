"""Stride-level features of the OpenSim joint angles (.mot).

For every stride in gait_stride_series.csv, each joint angle is cut to the stride window and 32 features are
computed (posture, range, phase-specific, temporal, derivative, frequency and nonlinear measures), plus a
101-point time-normalised trajectory. Angles of the leading leg use the stride window; angles of the opposite
leg use that leg's own cycle (STRIDE_DEFINITION.md, sections 5-6).
  Input:  <out_root>/gait_stride_series.csv, <out_root>/data_prep/cleaned_clinical_crf.csv
  Output: <out_root>/gait_advanced_kinematics_features.csv, <out_root>/gait_advanced_kinematics_trajectories.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CubicSpline

import nolds

from pipeline.config.config_manager import ConfigManager
from pipeline.mocap_io import parse_mot_data, resolve_site_folders, find_mot_path

warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_phase_plot_features(y, vel):
    if len(y) < 5:
        return np.nan, np.nan, np.nan, np.nan

    y_c = y - np.mean(y)
    v_c = vel - np.mean(vel)

    cov = np.cov(y_c, v_c)
    if not np.all(np.isfinite(cov)):
        return np.nan, np.nan, np.nan, np.nan

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    a, b = np.sqrt(eigenvalues)  # semi-major and semi-minor axes (proportional)

    area = np.pi * a * b

    major = max(a, b)
    minor = min(a, b)
    eccentricity = np.sqrt(1 - (minor**2 / major**2)) if major > 0 else np.nan

    half = len(y) // 2
    if half > 2:
        y1, v1 = y_c[:half], v_c[:half]
        y2, v2 = y_c[half:], v_c[half:]
        cov1 = np.cov(y1, v1)
        cov2 = np.cov(y2, v2)
        ev1, _ = np.linalg.eigh(cov1)
        ev2, _ = np.linalg.eigh(cov2)
        area1 = np.pi * np.sqrt(ev1[0]) * np.sqrt(ev1[1]) if np.all(ev1 > 0) else np.nan
        area2 = np.pi * np.sqrt(ev2[0]) * np.sqrt(ev2[1]) if np.all(ev2 > 0) else np.nan
        asym = abs(area1 - area2) / max(area1, area2) if max(area1, area2) > 0 else np.nan
    else:
        asym = np.nan

    return area, eccentricity, asym, major


def extract_features_1d(y, time_arr, t_start, t_end, swing_time):
    N = len(y)
    if N < 10:
        return {}

    dt = np.mean(np.diff(time_arr))
    if dt <= 0:
        dt = 0.01

    feats = {}

    # 1. Amplitude
    feats["max"] = np.max(y)
    feats["min"] = np.min(y)
    feats["mean"] = np.mean(y)
    feats["rom"] = feats["max"] - feats["min"]
    feats["rms"] = np.sqrt(np.mean(y**2))
    feats["std"] = np.std(y)

    # 2. Phase-specific
    if pd.notna(swing_time) and swing_time > 0:
        t_TO = t_end - swing_time
        stance_mask = time_arr <= t_TO
        swing_mask = time_arr > t_TO

        if np.sum(stance_mask) > 2:
            feats["stance_max"] = np.max(y[stance_mask])
            feats["stance_min"] = np.min(y[stance_mask])
            feats["stance_mean"] = np.mean(y[stance_mask])
            feats["stance_rom"] = feats["stance_max"] - feats["stance_min"]

        if np.sum(swing_mask) > 2:
            feats["swing_max"] = np.max(y[swing_mask])
            feats["swing_min"] = np.min(y[swing_mask])
            feats["swing_mean"] = np.mean(y[swing_mask])
            feats["swing_rom"] = feats["swing_max"] - feats["swing_min"]

    # 3. Temporal
    argmax_idx = np.argmax(y)
    argmin_idx = np.argmin(y)
    feats["time_to_max_pct"] = (argmax_idx / N) * 100
    feats["time_to_min_pct"] = (argmin_idx / N) * 100
    feats["time_delay_s"] = time_arr[argmax_idx] - t_start

    # 4. Derivatives
    vel = np.gradient(y, dt)
    acc = np.gradient(vel, dt)
    jerk = np.gradient(acc, dt)

    feats["vel_max"] = np.max(vel)
    feats["vel_mean_abs"] = np.mean(np.abs(vel))
    feats["acc_max"] = np.max(acc)
    feats["jerk_rms"] = np.sqrt(np.mean(jerk**2))
    feats["jerk_cost"] = np.trapezoid(jerk**2, dx=dt)

    zero_crossings = np.where(np.diff(np.sign(vel)))[0]
    feats["num_extrema"] = len(zero_crossings)

    # 5. PSD & Harmonics (using FFT for a single stride)
    yf = rfft(y)
    xf = rfftfreq(N, dt)
    power = np.abs(yf)**2

    if len(power) > 1:
        feats["dom_freq"] = xf[np.argmax(power[1:]) + 1]  # ignore DC
        feats["psd_amp"] = np.max(power[1:])

        even_h = np.sum(power[2::2])
        odd_h = np.sum(power[1::2])
        feats["harmonic_ratio"] = even_h / odd_h if odd_h > 0 else np.nan
        feats["index_harmonicity"] = power[1] / np.sum(power[1:7]) if len(power) >= 7 and np.sum(power[1:7]) > 0 else np.nan

    # 6. Regularity (Autocorrelation)
    y_c = y - np.mean(y)
    autocorr = np.correlate(y_c, y_c, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    if autocorr[0] > 0:
        autocorr /= autocorr[0]
        step_lag = N // 2
        if step_lag < len(autocorr):
            feats["step_reg"] = autocorr[step_lag]

    # 7. Complexity (Lyapunov & Phase Plot)
    try:
        if N >= 30:  # nolds requires some length
            feats["lyap_r"] = nolds.lyap_r(y, emb_dim=5, lag=1)
    except Exception:
        pass

    area, ecc, asym, major = compute_phase_plot_features(y, vel)
    feats["orbit_area"] = area
    feats["orbit_ecc"] = ecc
    feats["orbit_asym"] = asym

    # 8. Time-Normalized Trajectory (0 to 100%, 101 points)
    if t_end > t_start:
        t_norm = (time_arr - t_start) / (t_end - t_start)
        t_norm, unique_idx = np.unique(t_norm, return_index=True)
        y_unique = y[unique_idx]
        if len(t_norm) > 3:
            cs = CubicSpline(t_norm, y_unique)
            p_norm = np.linspace(0, 1, 101)
            feats["norm_traj"] = np.round(cs(p_norm), 5)
        else:
            feats["norm_traj"] = np.full(101, np.nan)
    else:
        feats["norm_traj"] = np.full(101, np.nan)

    return feats


def run(config_manager):
    print("=" * 70)
    print("STEP 3: extract_advanced_kinematics.py")
    print("=" * 70)
    cfg = config_manager.config
    raw_root = Path(cfg["paths"]["raw_root"])
    out_root = Path(cfg["paths"]["out_root"])

    stride_csv = out_root / "gait_stride_series.csv"
    if not stride_csv.exists():
        print("Error: run extract_stride_series_1m_offset.py first.")
        return None

    df_strides = pd.read_csv(stride_csv)

    actual_folders = resolve_site_folders(cfg["sites"], raw_root)
    sites_by_name = {s["name"]: s for s in cfg["sites"]}
    ignore_cols = ["time", "pelvis_tx", "pelvis_ty", "pelvis_tz"]

    results = []
    traj_results = []

    grouped = df_strides.groupby(["subject", "trial"])
    total_trials = len(grouped)
    print(f"Processing {total_trials} trials...")

    for i, ((subj, trial), group) in enumerate(grouped):
        if i % 10 == 0:
            print(f"  [{i}/{total_trials}] Processing {subj} {trial}...")

        mot_path = find_mot_path(subj, trial, actual_folders, sites_by_name)
        if mot_path is None:
            continue

        df_mot = parse_mot_data(mot_path)
        if df_mot is None or "time" not in df_mot.columns:
            continue

        angle_cols = [c for c in df_mot.columns if c not in ignore_cols]

        for _, row in group.iterrows():
            t_start = row["t_start"]
            t_end = row["t_end"]
            stride_idx = row["stride_index"]
            leading_side = row.get("leading_side", "")
            swing_time = float(row.get("swing_time_s", np.nan))

            contra_t_start = row.get("contra_t_start", np.nan)
            contra_t_end = row.get("contra_t_end", np.nan)
            contra_swing_time = float(row.get("contra_swing_time_s", np.nan))
            has_contra = pd.notna(contra_t_start) and pd.notna(contra_t_end)

            mask = (df_mot["time"] >= t_start) & (df_mot["time"] <= t_end)
            df_slice = df_mot[mask]

            if len(df_slice) < 10:
                continue

            time_arr = df_slice["time"].values

            # Contra columns are sliced from the contra leg's OWN paired complete
            # cycle, not this (ipsi/ref) window -- see pipeline/STRIDE_DEFINITION.md
            # Sec.5. Falls back to skipping contra columns for this stride if the
            # pairing wasn't available/valid (see extract_stride_series_1m_offset.py).
            df_slice_contra = None
            time_arr_contra = None
            if has_contra:
                mask_c = (df_mot["time"] >= contra_t_start) & (df_mot["time"] <= contra_t_end)
                df_slice_contra = df_mot[mask_c]
                if len(df_slice_contra) < 10:
                    df_slice_contra = None
                else:
                    time_arr_contra = df_slice_contra["time"].values

            out_row = {
                "subject": subj,
                "trial": trial,
                "stride_index": stride_idx,
                "leading_side": leading_side,
            }

            for col in angle_cols:
                is_bilateral = col.endswith("_r") or col.endswith("_l")
                is_ipsi = (col.endswith("_r") and leading_side == "R") or (col.endswith("_l") and leading_side == "L")

                if is_bilateral and not is_ipsi:
                    if df_slice_contra is None:
                        continue
                    y = df_slice_contra[col].values
                    feats = extract_features_1d(y, time_arr_contra, contra_t_start, contra_t_end, contra_swing_time)
                    suffix = "contra"
                else:
                    y = df_slice[col].values
                    feats = extract_features_1d(y, time_arr, t_start, t_end, swing_time)
                    suffix = "ipsi" if is_bilateral else f"{leading_side}_cycle"

                prefix = f"{col}_{suffix}"

                for k, v in feats.items():
                    if k == "norm_traj":
                        traj_row = {
                            "subject": subj,
                            "trial": trial,
                            "stride_index": stride_idx,
                            "leading_side": leading_side,
                            "joint_variable": prefix,
                        }
                        for p_idx, p_val in enumerate(v):
                            traj_row[f"p{p_idx}"] = p_val
                        traj_results.append(traj_row)
                    else:
                        out_row[f"{prefix}_{k}"] = round(v, 5) if pd.notna(v) else np.nan

            results.append(out_row)

    df_out = pd.DataFrame(results)
    out_path_csv = out_root / "gait_advanced_kinematics_features.csv"
    out_path_parquet = out_root / "gait_advanced_kinematics_features.parquet"

    df_out.to_csv(out_path_csv, index=False)
    print(f"Saved CSV: {out_path_csv}")
    try:
        df_out.to_parquet(out_path_parquet, index=False)
        print(f"Saved Parquet: {out_path_parquet}")
    except Exception as e:
        print(f"Notice: Parquet save skipped. (pip install pyarrow required): {e}")

    print(f"  Total stride rows: {len(df_out)}")
    print(f"  Total features extracted per row: {len(df_out.columns) - 4}")

    if traj_results:
        df_traj = pd.DataFrame(traj_results)
        traj_path_csv = out_root / "gait_advanced_kinematics_trajectories.csv"
        traj_path_parquet = out_root / "gait_advanced_kinematics_trajectories.parquet"

        df_traj.to_csv(traj_path_csv, index=False)
        print(f"Saved Trajectories CSV: {traj_path_csv}")
        try:
            df_traj.to_parquet(traj_path_parquet, index=False)
            print(f"Saved Trajectories Parquet: {traj_path_parquet}")
        except Exception:
            pass
        print(f"  Total trajectory rows: {len(df_traj)}")

    return df_out


def main():
    parser = argparse.ArgumentParser(description="Derive the 1,912-feature-per-stride kinematics table from .mot files")
    parser.add_argument("--config", type=str, default=None, help="Path to config.json")
    args = parser.parse_args()
    cm = ConfigManager(args.config)
    run(cm)


if __name__ == "__main__":
    main()
