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

_SETS = DATA / "analysis_sets"
TRAIN_FEATURES_CSV = _SETS / "raw_features_prepooling" / "Internal_set.csv"
TRAIN_CLINICAL_CSV = _SETS / "clinical" / "Internal_set.csv"
VAL_FEATURES_CSV = _SETS / "raw_features_prepooling" / "external_set.csv"
VAL_CLINICAL_CSV = _SETS / "clinical" / "external_set.csv"
FEATURES_CSV = TRAIN_FEATURES_CSV
CLINICAL_CSV = TRAIN_CLINICAL_CSV
CLINICAL_INTERNAL = TRAIN_CLINICAL_CSV
CLINICAL_EXTERNAL = VAL_CLINICAL_CSV

STRIDE_SERIES_INTERNAL = DATA / "stride_series" / "gait_stride_series.csv"
STRIDE_SERIES_EXTERNAL = DATA / "stride_series" / "gait_stride_series_external.csv"

TRAJ_CSV = DATA / "pipeline_output" / "gait_advanced_kinematics_trajectories.csv"
POOLED_FEATURES_CSV = DATA / "pipeline_output" / "gait_advanced_kinematics_features.csv"

MOTION_ROOT = DATA / "motion"

CLINICAL_EXTRA_CSV = _SETS / "clinical_extra.csv"
FIGURE_EXAMPLE_JSON = _SETS / "figure_example.json"

MODEL = DATA / "opensim" / "model_HC.osim"
GEOM = DATA / "opensim" / "Geometry"

WORKSPACE_ROOT = REPO
OUTPUT_DIR = OUT
OUTLIER_KEYS_CSV = OUT / "outlier_strides.csv"

for _p in (REPO / "lib", REPO / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
