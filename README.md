# Upper-arm posture during gait in Parkinson's disease — analysis code

Code for the paper *Internally rotated upper arm posture during gait as a candidate digital marker in
Parkinson's disease*. It computes every number, table and figure of the paper from OpenCap
markerless motion-capture recordings and clinical scores.

Participant data are not included (see *Data availability* in the paper).

## Layout

```
pipeline/   Stage 1: OpenCap motion files -> stride-level joint-angle features (896 features),
            then stride outlier removal and trial selection (build_analysis_set.py);
            stride definition in pipeline/STRIDE_DEFINITION.md
lib/        shared loaders and models (strides, feature pooling, mixed models, body diagrams, pose rendering)
analysis/   Stage 2: statistics reported in the paper
figures/    Figures 2-5 and Supplementary Figures S1-S7 (Figure 1 is a hand-drawn schematic)
paths.py    every input and output location
run_all.py  runs Stage 2 and the figures in order
```

## Environment

Python 3.12 (`pyopensim`, used for Figure 3, has no wheels for later versions); `pip install -r requirements.txt`
installs the tested versions. Random seeds are fixed in each script, and a full run reproduces every table and
figure of the paper; Figure 3, rendered with VTK, can differ in a few pixels between runs. The full run takes about
8 minutes on four cores.

## Input data

Put the files below under `data/` (or set `PDGAIT_DATA` to a folder with this layout).
`python run_all.py --check-inputs` reports what is missing.

| Path under `data/` | Content |
|---|---|
| `analysis_sets/raw_features_prepooling/{Internal_set,external_set}.csv` | stride-level features from Stage 1, before ipsilateral/contralateral pooling |
| `analysis_sets/clinical/{Internal_set,external_set}.csv` | group, age, sex, height, MDS-UPDRS, H&Y per participant |
| `stride_series/gait_stride_series{,_external}.csv` | joint-angle time series of the analysed strides (Stage 1) |
| `analysis_sets/clinical_extra.csv` | further clinical values per participant (columns below) |
| `analysis_sets/figure_example.json` | participant and trial drawn in Supplementary Figures S1-S2 (`{"subject": ..., "trial": ...}`) |
| `motion/<site>/<participant>/` | OpenCap `.mot` and `.trc` files |
| `opensim/` | OpenSim model used to draw Figure 3 |

Columns of `clinical_extra.csv` (empty where not applicable):

| Column | Content |
|---|---|
| `subject` | study code, as in the analysis sets |
| `updrs3_total` | MDS-UPDRS part III total (external set; empty if not rated) |
| `updrs3_upper`, `updrs3_lower` | MDS-UPDRS part III upper-limb subtotal (both sets) and lower-limb subtotal (internal set) |
| `more_affected_side` | more affected upper limb, `L` or `R` (internal set; empty if symmetric or not recorded) |
| `more_affected_ul` | more affected upper limb by MDS-UPDRS part III item scores, `L`, `R` or `S` (same on both sides) (patients, both sets) |
| `arm_dominance_fill` | handedness (`R`, `L`, `BOTH`) used where the analysis set has none (external-site participants) |
| `rigidity_upper`, `posture_3_13` | upper-limb rigidity (3.3, both arms) and posture (3.13) (external set) |
| `hy_stage` | Hoehn and Yahr stage (external set) |
| `height_fill`, `weight_kg_fill` | height and weight used where the analysis set has none (controls) |
| `on_PD_drug`, `LEDD_mg` | anti-parkinsonian medication on the recording day and levodopa-equivalent daily dose (external set) |
| `disease_duration_y` | recording date minus the patient-reported date of symptom onset, in years (external set, patients) |

## Running

```
python pipeline/run_pipeline.py --config pipeline/config/config_1m_offset.json   # Stage 1, once per set
python pipeline/build_analysis_set.py --features ... --trajectories ... --clinical ... --out ...
                                         # stride outlier rule and trial selection, once per set
python run_all.py                                                               # Stage 2 and figures
```

The analysis sets under `data/analysis_sets/` are the output of `build_analysis_set.py` with age, sex, group and
leading side added from the clinical table.

Results are written to `output/`. The values in the tables of the paper are taken from these outputs.

## Where each result comes from

| Paper | Script |
|---|---|
| Table 1 | `analysis/table1_demographics.py` |
| 896 mixed models, FDR, 42 significant features (95% CI, age coefficients) | `analysis/lmm_896.py` |
| Table 2, full models of the 42 features | `analysis/sig42_tables.py` |
| Effect sizes d, Figure 2 | `analysis/effect_rank.py`, `figures/fig2_body_map.py` |
| Mean upper-arm rotation, full coefficient table (Supplementary Table S2) | `analysis/armrot_lmm_coef.py` |
| Residual checks and cluster-robust estimates (Supplementary Table S2) | `analysis/lmm_assumptions.py` |
| Figure 3 | `analysis/posture_groupmean.py`, `analysis/posture_median_shoulder.py`, `figures/fig3_arm_posture.py` |
| Figure 4 | `figures/fig4_rotation_curves.py` |
| External replication, Figure 5, Supplementary Figure S4 | `analysis/external_summary.py`, `analysis/external_replication.py`, `figures/fig5_external.py`, `figures/figS3_S4_pca_external42.py` |
| SD and overlap of participant values, external range of motion, trunk rotation | `analysis/armrot_descriptive.py` |
| Redundancy of the upper-arm rotation features (Supplementary Figure S3) | `analysis/pca14.py`, `figures/figS3_S4_pca_external42.py` |
| 42 features refitted without age | `analysis/age_sensitivity.py` |
| Gait speed, posture and geometry covariates, arm-swing range of motion, trunk flexion and shoulder position by group, more affected arm, H&Y <= 2 (Supplementary Table S3) | `analysis/speed.py`, `analysis/sens_geom.py`, `analysis/quick_checks.py` |
| External controls left out one at a time (Supplementary Table S3) | `analysis/loo_external_controls.py` |
| Trial-to-trial consistency (ICC, MDC) | `analysis/reliability.py` |
| Clinical associations (Supplementary Table S4) | `analysis/clinical_link_base.py`, `analysis/clinical_link.py` |
| Upper-arm rotation by participant (Supplementary Figure S5) | `figures/figS5_individual.py` |
| Classification (Supplementary Table S5, Supplementary Figure S6) | `analysis/roc_demo_gait.py`, `figures/figS6_roc.py` |
| Joint-angle contributions (Supplementary Figure S7) | `analysis/shap_detail.py`, `analysis/shap_decomp.py`, `figures/figS7_shap.py` |
| Sign conventions (Supplementary Table S1) | `analysis/sign_check_base.py`, `analysis/sign_check.py` |
| Supplementary Figures S1-S2 | `figures/figS1_S2_angles_features.py` |

## License

MIT (see `LICENSE`).
