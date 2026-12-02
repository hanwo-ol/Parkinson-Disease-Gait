"""Mixed model for each of the 896 pooled gait features (internal set); Benjamini-Hochberg FDR over all 896.

value ~ group + age + C(sex) + C(leading_side), random intercept per participant, REML.
Output: output/pooled_feature_lmm_fdr.csv (group coefficient, 95% CI, Wald z, P, q; age coefficient and P),
        output/pooled_run_summary.txt
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths  # noqa: F401,E402  (adds lib/ to the import path)
from pooled_feature_lmm_fdr import main  # noqa: E402

if __name__ == "__main__":
    main()
