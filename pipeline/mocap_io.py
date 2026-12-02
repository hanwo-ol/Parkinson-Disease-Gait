"""OpenCap .trc/.mot reading, site and file lookup, and gait-event helpers.
Site folders, file-name templates and thresholds are read from the config file (pipeline/config/).
"""
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_id(subject_id):
    """Normalizes subject IDs to handle zero padding and formatting discrepancies.
    e.g. 'SITE001' -> 'site1', 'SITE1' -> 'site1', 'SITEA01_1' -> 'sitea1_1'
    """
    s = str(subject_id).strip().lower()
    match = re.match(r'([a-z]+)(\d+)(.*)', s)
    if not match:
        return s
    prefix, digits, suffix = match.groups()
    num = int(digits)
    suffix_clean = suffix.replace("-", "_").strip("_")
    if not suffix_clean:
        return f"{prefix}{num}"
    s_match = re.match(r'(\d+)(.*)', suffix_clean)
    if not s_match:
        return f"{prefix}{num}_{suffix_clean}"
    s_digits, s_rest = s_match.groups()
    s_num = int(s_digits)
    if s_rest:
        return f"{prefix}{num}_{s_num}_{s_rest.strip('_')}"
    return f"{prefix}{num}_{s_num}"


def parse_trc_cols_and_data(trc_path):
    """Parses an OpenCap/OpenSim .trc marker-trajectory file into a wide
    (Frame, Time, marker1_X, marker1_Y, marker1_Z, ...) DataFrame."""
    try:
        with open(trc_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        marker_line_idx = None
        for i, line in enumerate(lines):
            if line.startswith("Frame#") or line.startswith("Frame"):
                marker_line_idx = i
                break
        if marker_line_idx is None:
            return None, 60.0

        rate = 60.0
        if len(lines) > 2:
            meta_vals = lines[2].split()
            if len(meta_vals) > 0:
                try:
                    rate = float(meta_vals[0])
                except ValueError:
                    pass

        raw_cols = [c.strip() for c in lines[marker_line_idx].split('\t')]
        marker_names = [c for c in raw_cols if c and c not in ["Frame#", "Time", "Frame", "Time#"]]

        cols = ["Frame", "Time"]
        for m in marker_names:
            cols.extend([f"{m}_X", f"{m}_Y", f"{m}_Z"])

        body = "".join(lines[marker_line_idx + 2:])
        df = pd.read_csv(io.StringIO(body), sep=r"\s+", header=None, engine="python")
        df = df.iloc[:, :len(cols)].copy()
        df.columns = cols[:df.shape[1]]
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df, rate
    except Exception:
        return None, 60.0


def parse_mot_data(mot_path):
    """Parses an OpenSim inverse-kinematics .mot file (joint angles) into a
    long-format (time, <joint columns>) DataFrame."""
    try:
        with open(mot_path, 'r') as f:
            lines = f.readlines()
        start_idx = 0
        for i, line in enumerate(lines):
            if line.strip() == "endheader":
                start_idx = i + 1
                break
        if start_idx == 0:
            return None
        data_str = "".join(lines[start_idx:])
        return pd.read_csv(io.StringIO(data_str), sep=r"\s+", engine="python")
    except Exception as e:
        print(f"Failed to read {mot_path}: {e}")
        return None


def smooth(x, seconds, sample_rate):
    win = max(3, int(round(seconds * sample_rate)))
    if win % 2 == 0:
        win += 1
    if len(x) < win:
        return x.copy()
    kernel = np.ones(win) / win
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, kernel, mode="valid")


def project_horizontal(xyz, axis):
    return xyz[:, [0, 2]] @ axis


def trial_axes(midhip):
    horizontal = midhip[:, [0, 2]]
    valid = np.isfinite(horizontal).all(axis=1)
    if valid.sum() < 2:
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    start = np.nanmedian(horizontal[valid][:max(3, min(18, valid.sum()))], axis=0)
    end = np.nanmedian(horizontal[valid][-max(3, min(18, valid.sum())):], axis=0)
    forward = end - start
    norm = np.linalg.norm(forward)
    if norm < 0.25:
        span = np.nanpercentile(horizontal[valid], 95, axis=0) - np.nanpercentile(horizontal[valid], 5, axis=0)
        if abs(span[0]) >= abs(span[1]):
            forward = np.array([math.copysign(1.0, end[0] - start[0] or 1.0), 0.0])
        else:
            forward = np.array([0.0, math.copysign(1.0, end[1] - start[1] or 1.0)])
    else:
        forward = forward / norm
    lateral = np.array([-forward[1], forward[0]])
    return forward, lateral


def estimate_floor_y_stance(heel_xyz, toe_xyz, rate):
    v_heel = np.linalg.norm(np.gradient(heel_xyz, axis=0), axis=1) * rate
    v_toe = np.linalg.norm(np.gradient(toe_xyz, axis=0), axis=1) * rate

    stance_heel_y = heel_xyz[v_heel < 0.15, 1]
    stance_toe_y = toe_xyz[v_toe < 0.15, 1]

    all_stance_y = np.concatenate([stance_heel_y, stance_toe_y])
    if len(all_stance_y) > 10:
        return float(np.nanpercentile(all_stance_y, 5))
    all_y = np.concatenate([heel_xyz[:, 1], toe_xyz[:, 1]])
    return float(np.nanpercentile(all_y, 2))


def resolve_trial_filename(template, trial_name):
    """Resolves a site's filename template for a given trial name (e.g. '6m_2').

    Supports plain `{trial_name}` passthrough (most sites: `6m_2.trc`) and,
    for sites whose raw files are numbered independently of the trial name
    (some sites: `Walking_{n}.trc` / `Walking_{n+3}.mot`, a fixed +3 offset between
    the .trc and .mot indices), `{trial_idx}` / `{trial_idx_plus3}` extracted
    from the trailing digits of `trial_name`.
    """
    m = re.search(r"(\d+)$", trial_name)
    trial_idx = m.group(1) if m else trial_name
    trial_idx_plus3 = str(int(trial_idx) + 3) if trial_idx.isdigit() else trial_idx
    return template.format(trial_name=trial_name, trial_idx=trial_idx, trial_idx_plus3=trial_idx_plus3)


def resolve_site_folders(sites_config, raw_root):
    """Scans every configured site's directory once and returns
    {normalized_subject_id: (site_name, folder_path)}."""
    raw_root = Path(raw_root)
    actual_folders = {}
    for site in sites_config:
        site_dir = raw_root / site["relative_dir"]
        if not site_dir.exists():
            continue
        for p in site_dir.iterdir():
            if p.is_dir():
                actual_folders[normalize_id(p.name)] = (site["name"], p)
    return actual_folders


def find_subject_folder(subject_id, actual_folders):
    norm_id = normalize_id(subject_id)
    hit = actual_folders.get(norm_id)
    if not hit and str(subject_id).endswith("_1"):
        hit = actual_folders.get(normalize_id(str(subject_id)[:-2]))
    return hit


def load_all_active_trials_with_toe(config, cleaned_crf_df=None):
    """Loads every trial graded at the strict stride-extraction grade (config's
    `trial_protocol.stride_extraction_grades`, e.g. "O" only -- NOT the more
    lenient `accepted_grades` used for subject-level cohort inclusion in
    stage0) for every subject in the cleaned clinical CRF, parsing its .trc
    marker file and locating the heel/toe/mid-hip marker columns needed for
    gait-event detection.
    """
    cfg = config.config
    raw_root = Path(cfg["paths"]["raw_root"])
    out_root = Path(cfg["paths"]["out_root"])

    if cleaned_crf_df is None:
        crf_path = out_root / "data_prep" / "cleaned_clinical_crf.csv"
        if not crf_path.exists():
            raise FileNotFoundError(f"Cleaned CRF not found at {crf_path}.")
        cleaned_crf_df = pd.read_csv(crf_path)

    sites_config = cfg["sites"]
    trial_names = cfg["trial_protocol"]["trial_names"]
    accepted_grades = cfg["trial_protocol"]["stride_extraction_grades"]

    actual_folders = resolve_site_folders(sites_config, raw_root)
    sites_by_name = {s["name"]: s for s in sites_config}

    loaded_trials = []
    for _, row in cleaned_crf_df.iterrows():
        subj_raw = str(row["subject"]).strip()
        hit = find_subject_folder(subj_raw, actual_folders)
        if not hit:
            continue
        site_name, folder_path = hit
        site = sites_by_name[site_name]

        for trial_name in trial_names:
            grade = str(row.get(trial_name, "")).strip().upper()
            if grade not in accepted_grades:
                continue

            trc_file = resolve_trial_filename(site["trc_name_template"], trial_name)
            trc_path = folder_path / trc_file
            if not trc_path.exists():
                continue

            df, rate = parse_trc_cols_and_data(trc_path)
            if df is None:
                continue

            cols = df.columns
            L_calc = [c[:-2] for c in cols if "L_calc" in c or "LCalc" in c or "LHeel" in c or "L_heel" in c]
            R_calc = [c[:-2] for c in cols if "r_calc" in c or "RCalc" in c or "RHeel" in c or "r_heel" in c]
            midhip = [c[:-2] for c in cols if "midHip" in c or "RHJC" in c]
            L_toe = [c[:-2] for c in cols if "LBigToe" in c or "L_toe" in c or "LSmallToe" in c or "L_5meta" in c]
            R_toe = [c[:-2] for c in cols if "RBigToe" in c or "r_toe" in c or "RSmallToe" in c or "r_5meta" in c]

            if L_calc and R_calc and midhip and L_toe and R_toe:
                loaded_trials.append({
                    "subject": subj_raw,
                    "trial": trial_name,
                    "site": site_name,
                    "folder": folder_path,
                    "df": df,
                    "rate": rate,
                    "L_calc": L_calc[0],
                    "R_calc": R_calc[0],
                    "midhip": midhip[0],
                    "L_toe": L_toe[0],
                    "R_toe": R_toe[0],
                })
    return loaded_trials


def find_mot_path(subject, trial_name, actual_folders, sites_by_name):
    """Resolves the .mot (OpenSim IK) file path for a subject/trial using the
    same site-config templates as the .trc lookup above.
    """
    hit = find_subject_folder(subject, actual_folders)
    if not hit:
        return None
    site_name, folder_path = hit
    site = sites_by_name[site_name]
    mot_file = resolve_trial_filename(site["mot_name_template"], trial_name)
    mot_path = folder_path / mot_file
    return mot_path if mot_path.exists() else None
