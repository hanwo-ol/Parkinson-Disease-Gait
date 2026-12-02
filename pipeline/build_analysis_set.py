"""Stride outlier removal and trial selection for one analysis set (internal or external), run on that set's
Stage 1 output.

1. Outlier rule: for each joint angle (leading-leg and opposite-leg traces pooled) and each of the 101 points of the
   time-normalized cycle, mean and SD over all strides of the set; a stride is removed if any of its traces falls
   outside mean +/- 5 SD at any point.
2. Remaining strides are renumbered within each trial.
3. One trial per participant: the trial with the most remaining strides, ties to the earliest trial
   (a trial needs at least 2 strides; otherwise the best available trial is kept and flagged as tier 2).
   The analyses use up to the first two strides of the selected trial (lib/stride_capped_common.py, MAX_STRIDE).

Usage:
  python pipeline/build_analysis_set.py --features <gait_advanced_kinematics_features.csv>
      --trajectories <gait_advanced_kinematics_trajectories.csv> --clinical <cleaned_clinical_crf.csv> --out <folder>
Outputs in <folder>: features_single_trial.csv, trial_selection_report.csv, outlier_strides.csv, and the share of
strides removed by the outlier rule in each group (printed).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MIN_STRIDES = 2
KEY = ["subject", "trial", "stride_index"]


def strip_tag(joint_variable):
    for suf in ("_ipsi", "_contra", "_R_cycle", "_L_cycle"):
        if joint_variable.endswith(suf):
            return joint_variable[: -len(suf)]
    return joint_variable


def outlier_keys(traj_csv):
    traj = pd.read_csv(traj_csv, low_memory=False)
    p_cols = [c for c in traj.columns if c.startswith("p") and c[1:].isdigit()]
    traj = traj.assign(raw_joint=traj["joint_variable"].map(strip_tag))
    flagged = set()
    for _, sub in traj.groupby("raw_joint"):
        v = sub[p_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        m, s = np.nanmean(v, axis=0), np.nanstd(v, axis=0)
        bad = np.any((v < m - 5 * s) | (v > m + 5 * s), axis=1)
        flagged.update(map(tuple, sub.loc[bad, KEY].values))
    return flagged


def select_trials(df):
    t = df.groupby(["subject", "trial"]).agg(n_strides=("stride_index", "nunique")).reset_index()
    picks = []
    for subject, g in t.groupby("subject"):
        ok = g[g.n_strides >= MIN_STRIDES]
        tier = 1 if len(ok) else 2
        row = (ok if len(ok) else g).sort_values(["n_strides", "trial"], ascending=[False, True]).iloc[0]
        picks.append({"subject": subject, "trial": row.trial, "trial_selection_tier": tier, "n_strides": int(row.n_strides)})
    return pd.DataFrame(picks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--trajectories", required=True, type=Path)
    ap.add_argument("--clinical", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.features)
    keys = outlier_keys(a.trajectories)
    pd.DataFrame(sorted(keys), columns=KEY).to_csv(a.out / "outlier_strides.csv", index=False)

    df["_out"] = [k in keys for k in zip(df.subject, df.trial, df.stride_index)]
    grp = pd.read_csv(a.clinical)[["subject", "group"]].drop_duplicates("subject").set_index("subject").group
    share = df.groupby(df.subject.map(grp).rename("group"))["_out"].agg(["size", "sum"])
    share["pct_removed"] = 100 * share["sum"] / share["size"]
    print("strides removed by the outlier rule, by group:")
    print(share.rename(columns={"size": "n_strides", "sum": "n_removed"}).round(1).to_string())

    clean = df[~df._out].drop(columns="_out").sort_values(KEY).reset_index(drop=True)
    clean["stride_index"] = clean.groupby(["subject", "trial"]).cumcount() + 1
    picks = select_trials(clean)
    out = clean.merge(picks[["subject", "trial", "trial_selection_tier"]], on=["subject", "trial"], how="inner")
    out.to_csv(a.out / "features_single_trial.csv", index=False)
    picks.to_csv(a.out / "trial_selection_report.csv", index=False)
    print(f"{len(picks)} participants, {len(out)} stride rows; tier 2 (fewer than {MIN_STRIDES} strides): "
          f"{int((picks.trial_selection_tier == 2).sum())}")


if __name__ == "__main__":
    main()
