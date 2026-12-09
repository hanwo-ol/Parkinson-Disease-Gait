"""Run every step that produces the numbers and figures of the paper, in dependency order.

    python run_all.py                 # all steps
    python run_all.py --check-inputs  # only check that the input files are in place
    python run_all.py --from sens_geom

Stage 1 (OpenCap motion files -> stride features) is run separately: see pipeline/ and README.md.
"""
import argparse, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import paths  # noqa: E402

STEPS = [
    # group differences (896 features)
    "analysis/lmm_896.py",
    "analysis/age_sensitivity.py",
    "analysis/effect_rank.py",
    "analysis/table1_demographics.py",
    "analysis/sig42_tables.py",
    "analysis/armrot_lmm_coef.py",
    # external replication
    "analysis/external_summary.py",
    "analysis/external_replication.py",
    "analysis/pca14.py",
    "analysis/armrot_descriptive.py",
    # sensitivity, consistency, clinical
    "analysis/speed.py",
    "analysis/sens_geom.py",
    "analysis/loo_external_controls.py",
    "analysis/quick_checks.py",
    "analysis/reliability.py",
    "analysis/clinical_link_base.py",
    "analysis/clinical_link.py",
    # classification (secondary)
    "analysis/roc_demo_gait.py",
    "analysis/shap_detail.py",
    "analysis/shap_decomp.py",
    # checks reported in Methods
    "analysis/sign_check_base.py",
    "analysis/sign_check.py",
    "analysis/lmm_assumptions.py",
    # figures
    "analysis/posture_groupmean.py",
    "analysis/posture_median_shoulder.py",
    "figures/fig2_body_map.py",
    "figures/fig3_arm_posture.py",
    "figures/fig4_rotation_curves.py",
    "figures/fig5_external.py",
    "figures/figS1_S2_angles_features.py",
    "figures/figS3_S4_pca_external42.py",
    "figures/figS5_individual.py",
    "figures/figS6_roc.py",
    "figures/figS7_shap.py",
]

INPUTS = ["TRAIN_FEATURES_CSV", "TRAIN_CLINICAL_CSV", "VAL_FEATURES_CSV", "VAL_CLINICAL_CSV",
          "STRIDE_SERIES_INTERNAL", "STRIDE_SERIES_EXTERNAL", "MOTION_ROOT", "CLINICAL_EXTRA_CSV",
          "FIGURE_EXAMPLE_JSON", "MODEL"]


def check_inputs():
    missing = [n for n in INPUTS if not Path(getattr(paths, n)).exists()]
    for n in INPUTS:
        print(f"  {'ok     ' if n not in missing else 'MISSING'} {n}: {Path(getattr(paths, n)).relative_to(paths.DATA.parent) if paths.DATA.parent in Path(getattr(paths, n)).parents else getattr(paths, n)}")
    return not missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--from", dest="start")
    a = ap.parse_args()
    if not check_inputs():
        sys.exit("input files missing (see README.md, 'Input data')")
    if a.check_inputs:
        return
    steps = STEPS
    if a.start:
        idx = [i for i, s in enumerate(STEPS) if Path(s).stem == a.start]
        if not idx:
            sys.exit(f"unknown step {a.start}")
        steps = STEPS[idx[0]:]
    for s in steps:
        t0 = time.time()
        print(f"== {s}", flush=True)
        r = subprocess.run([sys.executable, str(REPO / s)], cwd=REPO)
        if r.returncode:
            sys.exit(f"step failed: {s}")
        print(f"   done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
