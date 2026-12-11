"""Paper Figs. 1-3, the drawn figures: overview (mb_hero.pdf), method (mb_technique.pdf) and the result on one real
photo (mb_real_principle.pdf).

They are TikZ drawings (figures_src/fig*.tex) around real images and numbers from this
repository: figures_src/make_assets.py prepares them in figures_src/assets (rig photo, robot depth, one real 1/8 s
photo with its measured streaks, one patch and its cepstrum, the twist estimate against the robot log).

Needs LuaLaTeX (TeX Live / MacTeX with fontspec, unicode-math, fontawesome5, TikZ) and the Helvetica Neue font of
macOS; elsewhere edit the \\setmainfont line of the .tex files.

    python experiments/fig_hero.py             # rebuild the assets, then both figures
Output: outputs/figures/mb_hero.pdf, mb_technique.pdf, mb_real_principle.pdf.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402

SRC = config.ROOT / "figures_src"
FIGS = {"fig1_overview": "mb_hero.pdf", "fig2_method": "mb_technique.pdf", "fig3_result": "mb_real_principle.pdf"}


def main() -> int:
    subprocess.run([sys.executable, str(SRC / "make_assets.py")], check=True)
    if shutil.which("lualatex") is None:
        print("lualatex not found: Figs. 1-3 are skipped (they are drawings; no number depends on them)")
        return 0
    config.FIG.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(SRC, tmp, dirs_exist_ok=True)
        for name, out in FIGS.items():
            r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-1500:])
                return 1
            shutil.copy(Path(tmp) / f"{name}.pdf", config.FIG / out)
            print(f"wrote outputs/figures/{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
