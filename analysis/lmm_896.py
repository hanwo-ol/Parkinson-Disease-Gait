import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import paths
from pooled_feature_lmm_fdr import main

if __name__ == "__main__":
    main()
