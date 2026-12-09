"""Supplementary Figure S7: joint-angle contributions to the classifier (shap_bodies.png from shap_decomp.py)
with panel letters a (internal set) and b (external set).
Output: output/figureS7_shap.png
"""
import sys as _sys; from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from paths import *  # noqa: F401,F403  (all input/output locations)
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

b = Image.open(OUT / "shap_bodies.png").convert("RGB")
PAD = 110
M = Image.new("RGB", (b.width + PAD, b.height), "white")
M.paste(b, (PAD, 0))
d = ImageDraw.Draw(M); f = ImageFont.truetype("arialbd.ttf", 72)
d.text((10, 0), "a", font=f, fill="#1d2433"); d.text((PAD + round(b.width * 0.515), 0), "b", font=f, fill="#1d2433")
M.save(OUT / "figureS7_shap.png", dpi=(300, 300))
print(M.size)
