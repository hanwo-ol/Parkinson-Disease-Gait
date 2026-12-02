"""Clinical table cleaning (Stage 1, step 0).

Reads the per-site clinical tables, maps raw column headers to standard names, applies the group labels, required
fields and manual exclusions, and keeps participants whose motion files exist. Sheet names, column mappings and
site paths are read from the config file (pipeline/config/).
"""
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pipeline.mocap_io import resolve_site_folders, find_subject_folder, resolve_trial_filename


def verify_physical_files(df, raw_root, config):
    """Filters the clinical dataframe to only keep subjects with intact MOT and TRC files."""
    cfg = config.config
    sites_config = cfg["sites"]
    trial_names = cfg["trial_protocol"]["trial_names"]
    accepted_grades = cfg["trial_protocol"]["accepted_grades"]

    actual_folders = resolve_site_folders(sites_config, raw_root)
    sites_by_name = {s["name"]: s for s in sites_config}

    print("\n[Stage 0] Auditing clinical subjects for physical .mot/.trc file existence...")
    valid_mask = []
    for _, row in df.iterrows():
        subj_raw = str(row["subject"]).strip()
        hit = find_subject_folder(subj_raw, actual_folders)
        if not hit:
            valid_mask.append(False)
            continue
        site_name, folder_path = hit
        site = sites_by_name[site_name]

        has_intact_pair = False
        for trial_name in trial_names:
            grade = str(row.get(trial_name, "")).strip().upper()
            if grade not in accepted_grades:
                continue
            trc_file = resolve_trial_filename(site["trc_name_template"], trial_name)
            mot_file = resolve_trial_filename(site["mot_name_template"], trial_name)
            if (folder_path / trc_file).exists() and (folder_path / mot_file).exists():
                has_intact_pair = True
                break

        valid_mask.append(has_intact_pair)

    filtered_df = df[valid_mask].copy()
    print(f"[Stage 0] Auditing complete: {len(filtered_df)} / {len(df)} subjects verified with physical mocap files.\n")
    return filtered_df


def is_missing(val):
    if pd.isna(val):
        return True
    val_str = str(val).strip()
    return val_str == "" or val_str == "-" or val_str.lower() in ["nan", "none"]


def get_mean_sd_str(series):
    val_series = series.dropna()
    if len(val_series) == 0:
        return "N/A"
    return f"{val_series.mean():.2f} ± {val_series.std():.2f}"


def get_count_pct_str(series, category):
    val_series = series.dropna()
    total = len(val_series)
    if total == 0:
        return "N/A"
    count = (val_series == category).sum()
    pct = (count / total) * 100
    return f"{count} ({pct:.1f}%)"


def generate_demographics_table(df, out_path, disease_value, control_value):
    disease_df = df[df["group"] == disease_value].copy()
    control_df = df[df["group"] == control_value].copy()

    n_tot, n_dis, n_ctl = len(df), len(disease_df), len(control_df)

    table_rows = []
    table_rows.append({"Variable": "Subject Count (n)", "Total (All)": str(n_tot), f"{disease_value}": str(n_dis), f"{control_value}": str(n_ctl), "Statistical Test": "N/A", "p-value": "N/A"})

    odds, p_sex = stats.fisher_exact([[(disease_df["sex"] == "F").sum(), (disease_df["sex"] == "M").sum()], [(control_df["sex"] == "F").sum(), (control_df["sex"] == "M").sum()]])
    table_rows.append({"Variable": "Sex (Female, %)", "Total (All)": get_count_pct_str(df["sex"], "F"), f"{disease_value}": get_count_pct_str(disease_df["sex"], "F"), f"{control_value}": get_count_pct_str(control_df["sex"], "F"), "Statistical Test": "Fisher's Exact Test", "p-value": f"{p_sex:.4f}" if p_sex >= 0.0001 else "<0.0001"})

    t_stat_age, p_age = stats.ttest_ind(disease_df["age"].dropna(), control_df["age"].dropna(), equal_var=False)
    table_rows.append({"Variable": "Age (years, Mean ± SD)", "Total (All)": get_mean_sd_str(df["age"]), f"{disease_value}": get_mean_sd_str(disease_df["age"]), f"{control_value}": get_mean_sd_str(control_df["age"]), "Statistical Test": "Independent t-test", "p-value": f"{p_age:.4f}" if p_age >= 0.0001 else "<0.0001"})

    t_stat_ht, p_height = stats.ttest_ind(disease_df["height_m"].dropna(), control_df["height_m"].dropna(), equal_var=False)
    table_rows.append({"Variable": "Height (m, Mean ± SD)", "Total (All)": get_mean_sd_str(df["height_m"]), f"{disease_value}": get_mean_sd_str(disease_df["height_m"]), f"{control_value}": get_mean_sd_str(control_df["height_m"]), "Statistical Test": "Independent t-test", "p-value": f"{p_height:.4f}" if p_height >= 0.0001 else "<0.0001"})

    t_stat_wt, p_weight = stats.ttest_ind(disease_df["weight_kg"].dropna(), control_df["weight_kg"].dropna(), equal_var=False)
    table_rows.append({"Variable": "Weight (kg, Mean ± SD)", "Total (All)": get_mean_sd_str(df["weight_kg"]), f"{disease_value}": get_mean_sd_str(disease_df["weight_kg"]), f"{control_value}": get_mean_sd_str(control_df["weight_kg"]), "Statistical Test": "Independent t-test", "p-value": f"{p_weight:.4f}" if p_weight >= 0.0001 else "<0.0001"})

    table_rows.append({"Variable": "Hoehn & Yahr Stage (Mean ± SD)", "Total (All)": get_mean_sd_str(df["HY_stage"]), f"{disease_value}": get_mean_sd_str(disease_df["HY_stage"]), f"{control_value}": "N/A", "Statistical Test": f"N/A ({disease_value} Only)", "p-value": "N/A"})
    table_rows.append({"Variable": "UPDRS Score (Mean ± SD)", "Total (All)": get_mean_sd_str(df["UPDRS"]), f"{disease_value}": get_mean_sd_str(disease_df["UPDRS"]), f"{control_value}": "N/A", "Statistical Test": f"N/A ({disease_value} Only)", "p-value": "N/A"})

    odds_leg, p_leg = stats.fisher_exact([[(disease_df["leg_dominance"] == "R").sum(), (disease_df["leg_dominance"] == "L").sum()], [(control_df["leg_dominance"] == "R").sum(), (control_df["leg_dominance"] == "L").sum()]])
    table_rows.append({"Variable": "Leg Dominance (Right, %)", "Total (All)": get_count_pct_str(df["leg_dominance"], "R"), f"{disease_value}": get_count_pct_str(disease_df["leg_dominance"], "R"), f"{control_value}": get_count_pct_str(control_df["leg_dominance"], "R"), "Statistical Test": "Fisher's Exact Test", "p-value": f"{p_leg:.4f}" if p_leg >= 0.0001 else "<0.0001"})

    odds_arm, p_arm = stats.fisher_exact([[(disease_df["arm_dominance"] == "R").sum(), (disease_df["arm_dominance"] == "L").sum()], [(control_df["arm_dominance"] == "R").sum(), (control_df["arm_dominance"] == "L").sum()]])
    table_rows.append({"Variable": "Arm Dominance (Right, %)", "Total (All)": get_count_pct_str(df["arm_dominance"], "R"), f"{disease_value}": get_count_pct_str(disease_df["arm_dominance"], "R"), f"{control_value}": get_count_pct_str(control_df["arm_dominance"], "R"), "Statistical Test": "Fisher's Exact Test", "p-value": f"{p_arm:.4f}" if p_arm >= 0.0001 else "<0.0001"})

    results_df = pd.DataFrame(table_rows)
    cols_order = ["Variable", "Total (All)", str(disease_value), str(control_value), "Statistical Test", "p-value"]
    results_df = results_df[cols_order]

    results_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return results_df


def download_sheet_as_csv(base_url, sheet_name):
    query = {"tqx": "out:csv", "sheet": sheet_name}
    url = f"{base_url}?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    with urllib.request.urlopen(req, timeout=10) as response:
        content = response.read()
    return content


def parse_clinical_df(source_data, filename, column_map):
    if isinstance(source_data, Path):
        try:
            df = pd.read_csv(source_data, header=0, encoding='utf-8-sig')
            if not any("피험자번호" in str(c) for c in df.columns):
                df = pd.read_csv(source_data, header=1, encoding='utf-8-sig')
        except Exception:
            df = pd.read_csv(source_data, header=1, encoding='utf-8-sig')
    else:
        df = pd.read_csv(io.BytesIO(source_data), header=0, encoding='utf-8-sig')
        if not any("피험자번호" in str(c) for c in df.columns):
            df = pd.read_csv(io.BytesIO(source_data), header=1, encoding='utf-8-sig')

    df.columns = [str(c).replace("\n", " ").replace("\r", " ").strip() for c in df.columns]

    # Keep only the first (leftmost) match per standard name -- guards against
    # sheets where a label like "TUG_2" recurs for an unrelated later column
    # group and gets disambiguated by pandas as "TUG_2.1", which still
    # contains the bare label as a substring (see parse_feasibility_df).
    rename_dict = {}
    assigned_std_names = set()
    for col in df.columns:
        for std_name, raw_patterns in column_map.items():
            if std_name in assigned_std_names:
                continue
            if any(pat in col for pat in raw_patterns):
                rename_dict[col] = std_name
                assigned_std_names.add(std_name)
                break

    df = df.rename(columns=rename_dict)
    df["source_file"] = filename
    return df


def parse_feasibility_df(source_data, filename, header_row, column_map):
    """Parses a site's '분석가능여부현황' (analysis-feasibility) sheet.

    Unlike the demographic sheets, these identify subjects via two POSITIONAL
    columns -- column 0 holds the site prefix as literal text (whatever short
    code your own sheet uses, read directly rather than assumed from config,
    since that's what the sheet itself contains) and column 1 holds the
    subject number -- rather than one combined ID column. One of our sites'
    sheets also has 2 extra blank/grouping header rows on top of the real
    header (hence the per-site `header_row`
    from config rather than a fixed value). Returns a DataFrame with a
    reconstructed `subject` column plus the standard-named override columns
    (TUG_1-3, 6m_1-3, ...).
    """
    if isinstance(source_data, Path):
        df = pd.read_csv(source_data, header=header_row, encoding='utf-8-sig')
    else:
        df = pd.read_csv(io.BytesIO(source_data), header=header_row, encoding='utf-8-sig')

    df.columns = [str(c).replace("\n", " ").replace("\r", " ").strip() for c in df.columns]

    site_prefix_col, num_col = df.columns[0], df.columns[1]
    subject_num = df[num_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["subject"] = df[site_prefix_col].astype(str).str.strip() + subject_num

    # These sheets repeat the TUG_1-3/6m_1-3 labels for two unrelated later
    # column groups (excluded-segment duration, distance-crop-confirmation
    # timing), which pandas disambiguates as "TUG_2.1", "6m_1.2", etc. Those
    # numeric suffixes still contain the bare label as a substring, so a plain
    # `pat in col` match would wrongly rename all three groups to the same
    # standard name. Keep only the first (leftmost = the actual grade column)
    # match per standard name. The raw site-prefix/subject-number columns are
    # also excluded here -- num_col's raw label ("피험자번호 (Sub Num)")
    # itself matches the "subject" pattern in column_map, which would
    # otherwise collide with the `subject` column just constructed above.
    already_consumed = {site_prefix_col, num_col}
    rename_dict = {}
    assigned_std_names = set()
    for col in df.columns:
        if col == "subject" or col in already_consumed:
            continue
        for std_name, raw_patterns in column_map.items():
            if std_name in assigned_std_names:
                continue
            if any(pat in col for pat in raw_patterns):
                rename_dict[col] = std_name
                assigned_std_names.add(std_name)
                break
    df = df.rename(columns=rename_dict)
    df["source_file"] = filename
    return df


def apply_feasibility_override(demographic_df, feasibility_df, override_cols):
    """Overrides `demographic_df`'s grade columns with `feasibility_df`'s values
    (the more up-to-date source) wherever a subject is present in the
    feasibility sheet -- subjects absent from it keep their demographic-sheet
    value untouched."""
    feas_indexed = feasibility_df.drop_duplicates(subset=["subject"], keep="last").set_index("subject")
    demographic_df = demographic_df.copy()
    for col in override_cols:
        if col not in feas_indexed.columns:
            continue
        feas_vals = demographic_df["subject"].map(feas_indexed[col])
        if col in demographic_df.columns:
            demographic_df[col] = feas_vals.where(feas_vals.notna(), demographic_df[col])
        else:
            demographic_df[col] = feas_vals
    return demographic_df


def check_grade_file_alignment(df, config_manager):
    """Cross-checks each subject's trial grades against whether the physical
    .trc/.mot pair actually exists on disk, for every configured trial name --
    catching both directions of drift: a grade of 'O'/accepted that has no
    backing file (would silently vanish downstream), and a physical file that
    exists for a trial NOT currently graded as usable (potentially recoverable
    data). Returns the mismatch DataFrame and also writes it to
    `data_prep/grade_file_alignment_report.csv`.
    """
    from pipeline.mocap_io import resolve_site_folders, find_subject_folder, resolve_trial_filename

    cfg = config_manager.config
    raw_root = Path(cfg["paths"]["raw_root"])
    out_root = Path(cfg["paths"]["out_root"])
    sites_config = cfg["sites"]
    trial_names = cfg["trial_protocol"]["trial_names"]
    stride_grades = set(cfg["trial_protocol"]["stride_extraction_grades"])

    actual_folders = resolve_site_folders(sites_config, raw_root)
    sites_by_name = {s["name"]: s for s in sites_config}

    mismatches = []
    for _, row in df.iterrows():
        subj = str(row["subject"]).strip()
        hit = find_subject_folder(subj, actual_folders)
        for trial_name in trial_names:
            grade = str(row.get(trial_name, "")).strip().upper()
            grade_says_usable = grade in stride_grades

            file_exists = False
            if hit:
                site_name, folder_path = hit
                site = sites_by_name[site_name]
                trc_path = folder_path / resolve_trial_filename(site["trc_name_template"], trial_name)
                mot_path = folder_path / resolve_trial_filename(site["mot_name_template"], trial_name)
                file_exists = trc_path.exists() and mot_path.exists()

            if grade_says_usable != file_exists:
                mismatches.append({
                    "subject": subj,
                    "trial": trial_name,
                    "grade": grade,
                    "grade_says_usable": grade_says_usable,
                    "physical_file_exists": file_exists,
                    "issue": "graded_usable_but_file_missing" if grade_says_usable else "file_exists_but_not_graded_usable",
                })

    mismatch_df = pd.DataFrame(mismatches)
    report_path = Path(out_root) / "data_prep" / "grade_file_alignment_report.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    mismatch_df.to_csv(report_path, index=False, encoding="utf-8-sig")
    n_missing = int((mismatch_df["issue"] == "graded_usable_but_file_missing").sum()) if len(mismatch_df) else 0
    n_recoverable = int((mismatch_df["issue"] == "file_exists_but_not_graded_usable").sum()) if len(mismatch_df) else 0
    print(f"[Stage 0] Grade/file alignment check: {n_missing} trial(s) graded usable with no physical file, "
          f"{n_recoverable} trial(s) have a physical file but aren't graded usable. Report: {report_path.name}")
    return mismatch_df


def run_stage0(config_manager):
    print("[Stage 0] Running clinical data preprocessing and demographics...")
    cfg = config_manager.config
    raw_root = Path(cfg["paths"]["raw_root"])
    out_root = Path(cfg["paths"]["out_root"])
    clinical_cfg = cfg["clinical_source"]
    group_cfg = cfg["group_labels"]

    data_prep_dir = out_root / "data_prep"
    data_prep_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_root / "plots" / "clinical"

    exclusions = {}
    exc_file = Path(clinical_cfg.get("exclusions_path", "pipeline/config/exclusions.json"))
    if exc_file.exists():
        with open(exc_file, "r", encoding="utf-8") as f:
            exclusions = json.load(f)

    crf_dir = raw_root / "01_clinical_crf"
    crf_dir.mkdir(parents=True, exist_ok=True)

    site_sheets = clinical_cfg["site_sheets"]
    override_cols = clinical_cfg["feasibility_override_cols"]
    demographic_frames = {}
    feasibility_frames = {}

    print(f"Attempting to fetch clinical + feasibility sheets live from Google Sheets "
          f"(demographic + feasibility per site, {len(site_sheets)} site(s))...")
    download_success = True
    for site_sheet in site_sheets:
        site = site_sheet["site"]
        demo_sheet, feas_sheet = site_sheet["demographic_sheet"], site_sheet["feasibility_sheet"]
        try:
            print(f"Downloading sheet: {demo_sheet}...")
            demo_csv = download_sheet_as_csv(clinical_cfg["sheet_base_url"], demo_sheet)
            (crf_dir / f"OpenCap_{demo_sheet}.csv").write_bytes(demo_csv)
            demographic_frames[site] = parse_clinical_df(demo_csv, f"OpenCap_{demo_sheet}.csv", clinical_cfg["column_map"])
            print(f"  Parsed {len(demographic_frames[site])} records.")

            print(f"Downloading sheet: {feas_sheet}...")
            feas_csv = download_sheet_as_csv(clinical_cfg["sheet_base_url"], feas_sheet)
            (crf_dir / f"OpenCap_{feas_sheet}.csv").write_bytes(feas_csv)
            feasibility_frames[site] = parse_feasibility_df(
                feas_csv, f"OpenCap_{feas_sheet}.csv", site_sheet["feasibility_header_row"], clinical_cfg["column_map"]
            )
            print(f"  Parsed {len(feasibility_frames[site])} records.")
        except Exception as e:
            print(f"Failed to download/parse sheets for site '{site}' live: {e}")
            download_success = False

    if not download_success:
        print(f"Live download failed or was incomplete. Falling back to local CRF files matching {clinical_cfg['local_fallback_glob']}...")
        demographic_frames, feasibility_frames = {}, {}
        for site_sheet in site_sheets:
            site = site_sheet["site"]
            demo_path = crf_dir / f"OpenCap_{site_sheet['demographic_sheet']}.csv"
            feas_path = crf_dir / f"OpenCap_{site_sheet['feasibility_sheet']}.csv"
            if not demo_path.exists() or not feas_path.exists():
                raise FileNotFoundError(f"No local fallback CRF found for site '{site}' at {demo_path} / {feas_path}")
            print(f"Loading local fallback files for site '{site}': {demo_path.name}, {feas_path.name}...")
            demographic_frames[site] = parse_clinical_df(demo_path, demo_path.name, clinical_cfg["column_map"])
            feasibility_frames[site] = parse_feasibility_df(
                feas_path, feas_path.name, site_sheet["feasibility_header_row"], clinical_cfg["column_map"]
            )

    frames = []
    for site_sheet in site_sheets:
        site = site_sheet["site"]
        overridden = apply_feasibility_override(demographic_frames[site], feasibility_frames[site], override_cols)
        frames.append(overridden)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(data_prep_dir / "step1_raw_combined_crf.csv", index=False, encoding="utf-8-sig")

    keep_cols = clinical_cfg["keep_cols"]
    for col in keep_cols:
        if col not in combined.columns:
            combined[col] = np.nan
    df = combined[keep_cols].copy()

    df["subject"] = df["subject"].astype(str).str.strip()
    df["group"] = df["group"].astype(str).str.strip()
    df["sex"] = df["sex"].astype(str).str.strip().str.upper()

    trial_names = cfg["trial_protocol"]["trial_names"]
    for col in ["TUG_1", "TUG_2", "TUG_3"] + trial_names:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: str(x).strip().upper() if pd.notna(x) else np.nan)

    all_prefixes = [p for s in cfg["sites"] for p in s["subject_prefixes"]]
    prefix_mask = pd.Series(False, index=df.index)
    for prefix in all_prefixes:
        prefix_mask |= df["subject"].str.startswith(prefix)
    df = df[prefix_mask].copy()
    df = df.drop_duplicates(subset=["subject"], keep="first")
    df.to_csv(data_prep_dir / "step2_deduplicated_crf.csv", index=False, encoding="utf-8-sig")

    active_exclusions = [str(k).strip() for k in exclusions.keys()]
    if active_exclusions:
        df = df[~df["subject"].isin(active_exclusions)].copy()

    df = df[df["group"].isin([group_cfg["disease_value"], group_cfg["control_value"]])].copy()

    accepted_grades = cfg["trial_protocol"]["accepted_grades"]
    has_valid_trial = pd.Series(False, index=df.index)
    for trial_name in trial_names:
        has_valid_trial |= df[trial_name].isin(accepted_grades)
    df = df[has_valid_trial].copy()
    df.to_csv(data_prep_dir / "step3_exclusions_applied_crf.csv", index=False, encoding="utf-8-sig")

    df["arm_dominance"] = df["arm_dominance"].astype(str).str.strip().str.upper()
    df["leg_dominance"] = df["leg_dominance"].astype(str).str.strip().str.upper()

    def _site_for_subject(subject_id):
        for site in cfg["sites"]:
            if any(str(subject_id).startswith(p) for p in site["subject_prefixes"]):
                return site["name"]
        return cfg["sites"][-1]["name"]

    df["site"] = df["subject"].apply(_site_for_subject)

    for idx, r in df.iterrows():
        subj_id = r["subject"]
        if subj_id.endswith("_1"):
            parent_id = subj_id[:-2]
            parent_rows = combined[combined["subject"].astype(str).str.strip() == parent_id]
            if len(parent_rows) > 0:
                parent_row = parent_rows.iloc[0]
                for col in ["age", "height_m", "weight_kg", "HY_stage", "UPDRS", "medication", "birth_year", "sex", "group", "arm_dominance", "leg_dominance"]:
                    if is_missing(r[col]) and not is_missing(parent_row[col]):
                        df.at[idx, col] = parent_row[col]

    for col in ["age", "height_m", "weight_kg", "HY_stage", "UPDRS", "birth_year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    min_weight = clinical_cfg.get("min_weight_kg", 20.0)
    df = df[~(df["weight_kg"] < min_weight)].copy()

    base_required = clinical_cfg["base_required_fields"]
    disease_required = group_cfg["disease_required_fields"]

    complete_idx = []
    for idx, r in df.iterrows():
        missing = any(is_missing(r[field]) for field in base_required)
        if r["group"] == group_cfg["disease_value"]:
            missing = missing or any(is_missing(r[field]) for field in disease_required)
        complete_idx.append(not missing)
    df = df[complete_idx].copy()

    df = verify_physical_files(df, raw_root, config_manager)

    final_path = data_prep_dir / "cleaned_clinical_crf.csv"
    df.to_csv(final_path, index=False, encoding="utf-8-sig")
    print(f"[Stage 0] Cleaned CRF saved to {final_path.name}")

    check_grade_file_alignment(df, config_manager)

    demographics_path = data_prep_dir / "demographics_table.csv"
    generate_demographics_table(df, demographics_path, group_cfg["disease_value"], group_cfg["control_value"])
    print(f"[Stage 0] Demographics table saved to {demographics_path.name}")

    try:
        from src.plotting import generate_clinical_plots
        generate_clinical_plots(df, plots_dir)
        print(f"[Stage 0] Clinical plots generated in {plots_dir}")
    except ImportError:
        print("[Stage 0] Skipping clinical plots (src.plotting not importable from this context).")

    return df
