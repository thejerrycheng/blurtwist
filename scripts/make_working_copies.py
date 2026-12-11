"""How the shipped photos were made: 1280 px working copies (JPEG quality 98, 4:4:4 chroma, area interpolation) of the
camera's full-resolution JPEGs, with their JSON sidecars copied alongside. Single thread, incremental.

    python scripts/make_working_copies.py data/real/originals/20261130 data/real/captures/20261130
"""
import shutil
import sys
from pathlib import Path

import cv2

cv2.setNumThreads(1)
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("*.jpg")):
    o = out / f.name
    if not o.exists():
        im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if im is None:
            continue
        im = cv2.resize(im, (1280, round(im.shape[0] * 1280 / im.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(o), im, [cv2.IMWRITE_JPEG_QUALITY, 98, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]); n += 1
    j = f.with_suffix(".json")
    if j.exists() and not (out / j.name).exists():
        shutil.copy(j, out / j.name)
print(n, "new working copies in", out, "| total", len(list(out.glob("*.jpg"))))
