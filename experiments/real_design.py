"""Paper Fig. "The robot as a programmable aperture" (mb_real_design) and macros Dz* in mb_real_app_numbers.tex.

Designed camera motion on the real rig (Sony a7R III, FE 16-35 mm at 16 mm, on the Franka FR3): the photographs of
robot/show_moves.py, as figure panels with measured quantities.

  orbit   f/22, 2 s. Still: the arm at rest. Orbit: the lens centre traces an 18 mm circle or heart in the lens plane while
          the axis keeps passing through a point 0.34 m ahead (exposure over the middle lap, path fraction 0.25-0.75).
          Measured: the outline of one fairy light in each photo (thresholded crop of the full-size JPEG): its extent in
          px, and for the circle the ratio of its width to its height.
  ramp    pan, 1/2 s, same path and exposure. "mid": the middle half of a slow move (near-constant speed, box kernel);
          "start": the first half of a move that starts from rest (accelerating). Measured: each frame's sharpness in the
          box region relative to the sharp frame (variance of the Laplacian), and the logged exposure window.
  (the aperture ladder, pan at 1/15 s from f/2.8 to f/22, is measured by real_benchmark.py and plotted by real_stats.py)

The light-trace measurements use the FULL-RESOLUTION JPEGs of the four f/22 shots (data/real/originals, not shipped; see
the README). Without them the figure is drawn from the 1280 px working copies and the measurements are written to
mb_real_design_workingcopies.json instead (trace sizes in working-copy pixels; not the paper's numbers).

    python experiments/real_design.py
Outputs: outputs/figures/mb_real_design.pdf, outputs/results/mb_real_design.json.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402


def find(d: Path, tag: str):
    h = sorted(d.glob(f"2*/*_{tag}.jpg"))
    return h[-1] if h else None


def light_shape(img, roi):
    """Largest bright blob in the region (one fairy light's trace): bbox width, height (px), aspect, area."""
    y0, x0, h, w = roi
    g = cv2.cvtColor(img[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY)
    t = max(80, int(np.percentile(g, 99.0)) - 30)
    m = (g >= t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bw, bh = int(st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_HEIGHT])
    return dict(w=bw, h=bh, aspect=bw / max(bh, 1), area=int(st[k, cv2.CC_STAT_AREA]))


def sharpness(img, roi):
    y0, x0, h, w = roi
    g = cv2.cvtColor(img[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F).var())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--originals", default=str(config.ORIGINALS))
    ap.add_argument("--captures", default=str(config.CAPTURES))
    ap.add_argument("--still", default="160331_529_still_f22_1p3s.jpg"); ap.add_argument("--circle", default="160509_904_orbit_circle.jpg")
    ap.add_argument("--heart", default="160436_214_orbit_heart2.jpg"); ap.add_argument("--star", default="160401_585_orbit_star.jpg")
    ap.add_argument("--lights", default="0.16,0.50,0.17,0.17", help="fairy-light region, fractions y0,x0,h,w")
    ap.add_argument("--box", default="0.53,0.19,0.32,0.26", help="cereal-box region, fractions y0,x0,h,w")
    a = ap.parse_args()
    O, C = Path(a.originals), Path(a.captures)
    out = {}
    pick = dict(still_f22=a.still, orbit_circle=a.circle, orbit_heart=a.heart, orbit_star=a.star)
    imgs = {}
    full = all((O / "20261130" / v).exists() for v in pick.values())
    if not full:
        print(f"full-resolution JPEGs not found in {O}: drawing from the working copies; trace sizes are NOT the paper's numbers")
    for k, v in pick.items():
        f = (O / "20261130" / v) if (O / "20261130" / v).exists() else (C / "20261130" / v)
        imgs[k] = cv2.imread(str(f))
    sc_ = imgs["still_f22"].shape[1]
    imgs = {k: (cv2.resize(v, (sc_, round(v.shape[0] * sc_ / v.shape[1]))) if v.shape[1] != sc_ else v) for k, v in imgs.items()}
    H, W = imgs["still_f22"].shape[:2]
    fr = lambda s: [int(round(float(v) * (H if i % 2 == 0 else W))) for i, v in enumerate(s.split(","))]  # noqa: E731
    L = fr(a.lights)
    for k, im in imgs.items():
        out[k] = light_shape(im, L)
        print(f"{k:13s} brightest light trace: {out[k]}")
    # ramp: working copies are enough for a sharpness ratio
    rm = {k: cv2.imread(str(find(C, k))) for k in ("ramp_pan_mid", "ramp_pan_start", "ramp_sharp")}
    h2, w2 = rm["ramp_sharp"].shape[:2]
    B = [int(round(float(v) * (h2 if i % 2 == 0 else w2))) for i, v in enumerate(a.box.split(","))]
    s0 = sharpness(rm["ramp_sharp"], B)
    for k in ("ramp_pan_mid", "ramp_pan_start"):
        rec = json.loads(next(C.glob(f"show/*/{k}.json")).read_text())
        out[k] = dict(sharp_rel=sharpness(rm[k], B) / s0, window_s=rec["window_measured"], tau=rec["tau"])
        print(f"{k:15s} detail relative to the sharp frame {out[k]['sharp_rel']:.3f}; exposure window {rec['window_measured'][0]:.2f}-{rec['window_measured'][1]:.2f} s of the move")
    json.dump(out, open(config.RES / ("mb_real_design.json" if full else "mb_real_design_workingcopies.json"), "w"), indent=1)

    mb_style.apply()
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.1), gridspec_kw=dict(height_ratios=[1, 1]))
    y0, x0, h, w = L
    pad = int(0.6 * h)
    big = (max(0, y0 - pad // 3), max(0, x0 - pad // 3), h + pad, w + pad)
    for j, (k, t) in enumerate([("still_f22", "(a) f/22, at rest"), ("orbit_circle", "(b) f/22 + circle"), ("orbit_heart", "(c) f/22 + heart"), ("orbit_star", "(d) f/22 + star")]):
        im = imgs[k][big[0]:big[0] + big[2], big[1]:big[1] + big[3], ::-1]
        axs[0, j].imshow(im); axs[0, j].set_title(t, fontsize=8, loc="left", pad=2); axs[0, j].axis("off")
    f2 = cv2.imread(str(find(C, "still_f2p8")))
    for j, (k, t) in enumerate([("ramp_sharp", "(e) at rest, 1/30 s"), ("ramp_pan_mid", "(f) 1/2 s, constant speed"), ("ramp_pan_start", "(g) 1/2 s, from rest")]):
        im = rm[k][B[0]:B[0] + B[2], B[1]:B[1] + B[3], ::-1]
        axs[1, j].imshow(im); axs[1, j].set_title(t, fontsize=8, loc="left", pad=2); axs[1, j].axis("off")
    if f2 is not None:
        sc = f2.shape[1] / W
        bb = [int(v * sc) for v in big]
        axs[1, 3].imshow(f2[bb[0]:bb[0] + bb[2], bb[1]:bb[1] + bb[3], ::-1]); axs[1, 3].set_title("(h) f/2.8, the lens's widest", fontsize=8, loc="left", pad=2)
    axs[1, 3].axis("off")

    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.4)
    fig.savefig(config.FIG / "mb_real_design.pdf", dpi=300); plt.close(fig)
    print("wrote outputs/figures/mb_real_design.pdf, outputs/results/" + ("mb_real_design.json" if full else "mb_real_design_workingcopies.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
