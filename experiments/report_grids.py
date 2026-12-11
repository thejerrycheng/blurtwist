"""Paper Figs. "Hardware setup", "Deblurring real takes" and "Robot as aperture": the image grids laid out in LaTeX.

These three figures are tables of photos, so the script only prepares the images and, for the deblurring grid, the
LaTeX table with the per-tile PSNR / SSIM; the report \\input{}s that table and \\includegraphics{} the images.

  setup    copies the rig photo and the labelled CAD render of the camera mount (data/assets/photos/).
  deblur   six frames (12-19 px and 34-83 px of blur), five columns each: photo, NAFNet, ours (A: constant twist),
           ours (B: logged path), frame at rest. Labels: PSNR (dB) / SSIM against the rest frame; bold: best per row.
  bokeh    the fairy-light region (the same 300x225 px window) of the real designed-motion photos: lens-only stills
           at f/22 and f/2.8, five robot orbits (circle, heart, star; two sessions), a 1/2 s pan at rest, at constant
           speed and accelerating, plus one full frame of a heart orbit.

    python experiments/report_grids.py
Inputs: data/real/captures/20261130/*.jpg, mb_real_deblur.json and the crops experiments/real_deblur.py writes to
        outputs/assets/deblur_gallery/, data/assets/photos/.
Outputs: outputs/figures/{setup,deblur,bokeh}/*.jpg, outputs/numbers/mb_deblur_grid.tex.
"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402

GALLERY = config.ASSETS / "deblur_gallery"          # crops written by experiments/real_deblur.py
SESSION = config.CAPTURES / "20261130"              # designed-motion photos

# deblurring grid: two blocks of three frames (session, tag); left = moderate blur, right = long blur incl. a failure
DEBLUR_BLOCKS = [[("merged_sweep", "roll_1-4_r0"), ("merged_sweep", "pan_1-15_r0"), ("20261130_150219", "roll_1-4_r0")],
                 [("merged_sweep", "mix6_1-8_r0"), ("20261130_150219", "pan_1-4_r0"), ("20261130_150219", "mix2_1-4_r0")]]
DEBLUR_COLS = [("blurred", "Photo"), ("nafnet", "NAFNet"), ("box_model", "Ours (A)"), ("ours", "Ours (B)"), ("sharp", "At rest")]
TILE_WIDTH = r"0.088\textwidth"                     # ten tiles across the page, plus two label columns

# bokeh: capture stem -> output name; all cropped to the same window around the fairy lights
BOKEH = {"150836_901_still_f22": "f22", "151029_232_still_f2p8": "f2p8",
         "150916_904_orbit_circle": "circle1", "160509_904_orbit_circle": "circle2",
         "150959_729_orbit_heart": "heart1", "160436_214_orbit_heart2": "heart2", "160401_585_orbit_star": "star",
         "151201_980_ramp_sharp": "ramp_rest", "151116_040_ramp_pan_mid": "ramp_const", "151140_863_ramp_pan_start": "ramp_accel"}
LIGHTS_BOX = (620, 100, 920, 325)                   # x0, y0, x1, y1 in the 1280 px captures
FULL_FRAME = ("160436_214_orbit_heart2", "full_heart")


def setup():
    out = config.FIG / "setup"; out.mkdir(parents=True, exist_ok=True)
    src = config.ASSETS_IN / "photos"
    for a, b in (("real_rig_photo.jpg", "setup_robot.jpg"), ("mount_exploded_labeled.png", "setup_cad.png")):
        shutil.copy(src / a, out / b)
    print("wrote outputs/figures/setup/ (2 images)")


def deblur():
    rows = {(r["session"], r["tag"]): r for r in json.load(open(config.result("mb_real_deblur.json")))["rows"]}
    out = config.FIG / "deblur"; out.mkdir(parents=True, exist_ok=True)
    # labels as in the plots: \figttl (7 pt bold) and \figtxt (6.5 pt), both defined in the report's preamble
    tex = [r"\setlength{\tabcolsep}{0.6pt}\renewcommand{\arraystretch}{0.9}",
           r"\begin{tabular}{@{}l@{\hspace{2pt}}ccccc@{\hspace{6pt}}l@{\hspace{2pt}}ccccc@{}}",
           " & ".join(([""] + [r"\figttl{" + n + "}" for _, n in DEBLUR_COLS]) * 2) + r"\\"]
    for i in range(3):
        imgs, labels = [], []
        for block in DEBLUR_BLOCKS:
            ses, tag = block[i]; r = rows[(ses, tag)]
            best = max(("blurred", "nafnet", "box_model", "ours"), key=lambda k: r["psnr_" + k])
            motion = tag.split("_")[0]; motion = "mixed" if motion.startswith("mix") else motion
            imgs.append(r"\figtxt{\begin{tabular}[c]{@{}l@{}}" + motion + r"\\" + f"{round(r['blur_box_px'])}" + r"\,px\end{tabular}}")
            labels.append("")
            for k, _ in DEBLUR_COLS:
                name = f"{ses}_{tag}_{k}.jpg"
                shutil.copy(GALLERY / f"deblur_{ses}_{tag}_{k}.jpg", out / name)
                imgs.append(r"\raisebox{-0.5\height}{\includegraphics[width=" + TILE_WIDTH + "]{figures/deblur/" + name + "}}")
                if k == "sharp":
                    labels.append(r"\figtxt{reference}"); continue
                t = f"{r['psnr_' + k]:.1f}/{r['ssim_' + k]:.2f}"
                labels.append(r"\figtxt{" + (r"\textbf{" + t + "}" if k == best else t) + "}")
        tex += [" & ".join(imgs) + r"\\", " & ".join(labels) + r"\\[3pt]"]
    tex.append(r"\end{tabular}")
    (config.NUM / "mb_deblur_grid.tex").write_text("\n".join(tex) + "\n")
    print("wrote outputs/numbers/mb_deblur_grid.tex and outputs/figures/deblur/ (30 crops)")


def bokeh():
    out = config.FIG / "bokeh"; out.mkdir(parents=True, exist_ok=True)
    for stem, name in BOKEH.items():
        Image.open(SESSION / f"{stem}.jpg").crop(LIGHTS_BOX).save(out / f"{name}.jpg", quality=92)
    Image.open(SESSION / f"{FULL_FRAME[0]}.jpg").save(out / f"{FULL_FRAME[1]}.jpg", quality=90)
    print(f"wrote outputs/figures/bokeh/ ({len(BOKEH) + 1} images)")


def main() -> int:
    if not GALLERY.exists():
        print("no deblurring crops in outputs/assets/deblur_gallery: run experiments/real_deblur.py first"); return 1
    setup(); deblur(); bokeh()
    return 0


if __name__ == "__main__":
    sys.exit(main())
