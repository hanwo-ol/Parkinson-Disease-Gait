#!/usr/bin/env python3
"""Stage 1: OpenCap recordings -> stride-level joint-angle features.

Chains clinical table cleaning (stage0_clinical_prep.py), stride segmentation from heel strikes
(extract_stride_series_1m_offset.py) and feature extraction from the OpenSim joint angles
(extract_advanced_kinematics.py). All sites, paths and thresholds come from the config file:
    python pipeline/run_pipeline.py --config pipeline/config/config_1m_offset.json
Stride outlier removal and trial selection follow in build_analysis_set.py.
"""
import argparse
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # repository root, so that `pipeline` is importable

from pipeline.config.config_manager import ConfigManager
from pipeline.stage0_clinical_prep import run_stage0
from pipeline.extract_stride_series_1m_offset import run as run_extract_stride_series
from pipeline.extract_advanced_kinematics import run as run_extract_advanced_kinematics


def parse_args():
    parser = argparse.ArgumentParser(description="Run the OpenCap raw-extraction pipeline end to end")
    parser.add_argument("--config", type=str, default=None, help="Path to config.json (defaults to pipeline/config/default_config.json)")
    parser.add_argument("--skip-stage0", action="store_true", help="Skip clinical CRF cleaning (reuse existing cleaned_clinical_crf.csv)")
    parser.add_argument("--skip-stride-series", action="store_true", help="Skip HS-based stride segmentation (reuse existing gait_stride_series.csv)")
    return parser.parse_args()


def main():
    args = parse_args()
    cm = ConfigManager(args.config)

    if not args.skip_stage0:
        run_stage0(cm)
    else:
        print("Skipping stage0 (clinical CRF cleaning) -- reusing existing cleaned_clinical_crf.csv")

    if not args.skip_stride_series:
        run_extract_stride_series(cm)
    else:
        print("Skipping stride-series extraction -- reusing existing gait_stride_series.csv")

    run_extract_advanced_kinematics(cm)

    print("\n=== Stage 1 completed ===")


if __name__ == "__main__":
    main()
