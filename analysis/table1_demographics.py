"""Table 1: participant characteristics of the analysed participants (aggregates only).
Continuous variables: mean +- SD (n shown if missing), Welch t test PD vs HC within each set. Sex: n (%), Fisher exact test.
Handedness: right-handed / participants with a record, Fisher exact test. H&Y: median [IQR], values outside 1-5 treated
as missing. MDS-UPDRS part III total. More affected upper limb (patients). Disease duration (external set):
median [IQR]. Medication on the recording day.
Values not carried in the analysis sets are read from analysis_sets/clinical_extra.csv. Output: output/table1.csv
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

from stride_capped_common import load_feature_clinical_pair, TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV, VAL_FEATURES_CSV, VAL_CLINICAL_CSV

num = lambda s: pd.to_numeric(s, errors="coerce")
rows = []
for set_, (fc, cc) in {"Internal": (TRAIN_FEATURES_CSV, TRAIN_CLINICAL_CSV), "External": (VAL_FEATURES_CSV, VAL_CLINICAL_CSV)}.items():
    df, _ = load_feature_clinical_pair(fc, cc)
    keep = set(df.subject)
    c = pd.read_csv(cc)
    c = c[c.subject.isin(keep)].drop_duplicates("subject")
    c["HY"] = num(c.HY_stage).where(lambda v: v.between(1, 5))
    c["UPDRS3"] = num(c.UPDRS)
    X = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").reindex(c.subject)
    if set_ == "External":   # rated MDS-UPDRS part III totals from the item sheet
        c["UPDRS3"] = X.updrs3_total.to_numpy()
    # external-site controls: empty height / weight cells filled from the site record
    for col, fill in (("height_m", X.height_fill), ("weight_kg", X.weight_kg_fill)):
        c[col] = num(c[col]).where(num(c[col]).notna() | (c.group != "Control"), fill.to_numpy())
    h = num(c.height_m); c["height_m"] = h.where(h <= 3, h / 100)   # one entry recorded in cm
    g = {k: c[c.group == v] for k, v in (("PD", "Parkinson"), ("HC", "Control"))}

    def cont(col, label, scale=1.0, fmt="{:.1f}"):
        out = {"Set": set_, "Variable": label}
        for k in ("PD", "HC"):
            v = num(g[k][col]) * scale
            n = v.notna().sum()
            out[k] = (f"{fmt.format(v.mean())} ± {fmt.format(v.std())}" + (f" (n = {n})" if n < len(g[k]) else "")) if n else "—"
        a, b = num(g["PD"][col]).dropna(), num(g["HC"][col]).dropna()
        out["p"] = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        rows.append(out)

    rows.append({"Set": set_, "Variable": "n", "PD": str(len(g["PD"])), "HC": str(len(g["HC"])), "p": np.nan})
    cont("age", "Age, years")
    m = {k: int((g[k].sex == "M").sum()) for k in g}
    rows.append({"Set": set_, "Variable": "Male, n (%)", **{k: f"{m[k]} ({100 * m[k] / len(g[k]):.0f}%)" for k in g},
                 "p": stats.fisher_exact([[m["PD"], len(g["PD"]) - m["PD"]], [m["HC"], len(g["HC"]) - m["HC"]]]).pvalue})
    cont("height_m", "Height, cm", 100)
    cont("weight_kg", "Weight, kg")
    # handedness: analysis-set entry, else the site record; right-handed vs any other entry, Fisher exact test
    hand = c.arm_dominance.map(lambda v: None if pd.isna(v) or not str(v).strip() else str(v).strip().upper())
    hand = hand.where(hand.notna(), X.arm_dominance_fill.to_numpy())
    rh = {k: (int((hand[g[k].index] == "R").sum()), int(hand[g[k].index].notna().sum())) for k in g}
    rows.append({"Set": set_, "Variable": "Right-handed, n / N", **{k: f"{rh[k][0]} / {rh[k][1]}" for k in g},
                 "p": stats.fisher_exact([[rh["PD"][0], rh["PD"][1] - rh["PD"][0]], [rh["HC"][0], rh["HC"][1] - rh["HC"][0]]]).pvalue})
    hy = g["PD"].HY.dropna()
    rows.append({"Set": set_, "Variable": "Hoehn & Yahr, median [IQR]",
                 "PD": f"{hy.median():.1f} [{hy.quantile(.25):.1f}–{hy.quantile(.75):.1f}]" + (f" (n = {len(hy)})" if len(hy) < len(g["PD"]) else ""),
                 "HC": "—", "p": np.nan})
    u = g["PD"].UPDRS3.dropna()
    rows.append({"Set": set_, "Variable": "MDS-UPDRS Part III", "PD": f"{u.mean():.1f} ± {u.std():.1f}" + (f" (n = {len(u)})" if len(u) < len(g["PD"]) else ""),
                 "HC": "—", "p": np.nan})
    # more affected upper limb by MDS-UPDRS part III item scores (S = same score on both sides)
    ma = X.more_affected_ul.reindex(g["PD"].subject)
    nma = int(ma.notna().sum())
    rows.append({"Set": set_, "Variable": "More affected upper limb, left / right / symmetric, n", "HC": "—", "p": np.nan,
                 "PD": " / ".join(str(int((ma == s).sum())) for s in "LRS") + (f" (n = {nma})" if nma < len(g["PD"]) else "")})
    dd = X.disease_duration_y.reindex(g["PD"].subject).dropna() if set_ == "External" else pd.Series(dtype=float)
    rows.append({"Set": set_, "Variable": "Disease duration, years, median [IQR]", "HC": "—", "p": np.nan,
                 "PD": f"{dd.median():.1f} [{dd.quantile(.25):.1f}–{dd.quantile(.75):.1f}]" if len(dd) else "not recorded"})
    if set_ == "Internal":
        # internal: CRF item "taken before recording on the day" (O/X)
        med = g["PD"].medication.astype(str).str.strip().str.upper()
        nrec = int(med.isin(["O", "X"]).sum())
        on_txt, ledd_txt = f"{int((med == 'O').sum())} / {nrec}", "not recorded"
    else:
        # external: anti-parkinsonian prescription active on the recording day, from medical-record review;
        # LEDD by Tomlinson 2010 factors (levodopa IR 1, CR 0.75, amantadine 1, pramipexole 100)
        e = pd.read_csv(CLINICAL_EXTRA_CSV).set_index("subject").reindex(g["PD"].subject)
        on, l = e.on_PD_drug.astype(bool), e.LEDD_mg
        on_txt = f"{int(on.sum())} / {int(on.notna().sum())}"
        ledd_txt = f"{l.median():.0f} [{l.quantile(.25):.0f}–{l.quantile(.75):.0f}]"
    rows.append({"Set": set_, "Variable": "On anti-parkinsonian medication at recording, n / N", "PD": on_txt, "HC": "—", "p": np.nan})
    rows.append({"Set": set_, "Variable": "LEDD, mg/day, median [IQR]", "PD": ledd_txt, "HC": "—", "p": np.nan})
t = pd.DataFrame(rows)
t["p"] = t.p.map(lambda x: "" if pd.isna(x) else ("< 0.001" if x < 0.001 else f"{x:.3f}"))
t.to_csv(OUT / "table1.csv", index=False)
pd.set_option("display.width", 200)
print(t.to_string(index=False))
