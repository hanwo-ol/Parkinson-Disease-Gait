"""All input and output locations, in one place.

Participant data are not part of this repository. Place them under ``data/`` as listed in README.md, or
point the environment variable ``PDGAIT_DATA`` to another folder with the same layout.
All results are written under ``output/``.
"""
import os
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    _s.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PDGAIT_DATA", REPO / "data"))
OUT = REPO / "output"
POSTURE_DIR = OUT / "posture"
for _d in (OUT, POSTURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# analysis sets (one row per stride; built by the pipeline)
_SETS = DATA / "analysis_sets"
TRAIN_FEATURES_CSV = _SETS / "raw_features_prepooling" / "Internal_set.csv"
TRAIN_CLINICAL_CSV = _SETS / "clinical" / "Internal_set.csv"
VAL_FEATURES_CSV = _SETS / "raw_features_prepooling" / "external_set.csv"
VAL_CLINICAL_CSV = _SETS / "clinical" / "external_set.csv"
FEATURES_CSV = TRAIN_FEATURES_CSV
CLINICAL_CSV = TRAIN_CLINICAL_CSV
CLINICAL_INTERNAL = TRAIN_CLINICAL_CSV
CLINICAL_EXTERNAL = VAL_CLINICAL_CSV

# gait-cycle time series of the analysed strides (pipeline output)
STRIDE_SERIES_INTERNAL = DATA / "stride_series" / "gait_stride_series.csv"
STRIDE_SERIES_EXTERNAL = DATA / "stride_series" / "gait_stride_series_external.csv"

# pipeline outputs used by the shared loaders
TRAJ_CSV = DATA / "pipeline_output" / "gait_advanced_kinematics_trajectories.csv"
POOLED_FEATURES_CSV = DATA / "pipeline_output" / "gait_advanced_kinematics_features.csv"

# OpenCap motion files (.mot / .trc), one folder per site and participant
MOTION_ROOT = DATA / "motion"

# clinical values not carried in the analysis sets (one row per participant; columns in README.md)
CLINICAL_EXTRA_CSV = _SETS / "clinical_extra.csv"
# participant and trial drawn in Supplementary Figures S1-S2 ({"subject": ..., "trial": ...})
FIGURE_EXAMPLE_JSON = _SETS / "figure_example.json"

# OpenSim model used only to draw Figure 3
MODEL = DATA / "opensim" / "model_HC.osim"
GEOM = DATA / "opensim" / "Geometry"

# shared loaders write to the same output folder
WORKSPACE_ROOT = REPO
OUTPUT_DIR = OUT
OUTLIER_KEYS_CSV = OUT / "outlier_strides.csv"

for _p in (REPO / "lib", REPO / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
