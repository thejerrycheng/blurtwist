"""Paper Fig. 1 (hero, mb_hero.pdf): a hand-drawn TikZ diagram (figures_src/hero/mb_hero.tex) of the arm, the camera,
one exposure and what the blur gives back. It carries no measured numbers.

Needs LuaLaTeX (TeX Live / MacTeX, with fontspec, unicode-math, TeX Gyre Termes Math and TikZ) and the Helvetica
system font of macOS (/System/Library/Fonts/Helvetica.ttc); elsewhere edit the \\setmainfont line of the .tex file.

    python experiments/fig_hero.py
Output: outputs/figures/mb_hero.pdf.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402

SRC = config.ROOT / "figures_src" / "hero" / "mb_hero.tex"


def main() -> int:
    if shutil.which("lualatex") is None:
        print("lualatex not found: the hero figure is skipped (it is a drawing; no result depends on it)")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(SRC, tmp)
        r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", SRC.name], cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-1500:])
            return 1
        shutil.copy(Path(tmp) / "mb_hero.pdf", config.FIG / "mb_hero.pdf")
    print("wrote outputs/figures/mb_hero.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
