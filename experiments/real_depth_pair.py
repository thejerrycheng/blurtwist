"""Depth map of the real scene from the robot's own stereo pair (paper Sec. 4 "robot depth", Fig. "measure" (b), macros
Dp* in mb_real_app_numbers.tex): the two sharp photos robot/blur_calib.py static takes
with the camera trucked -b/2 and +b/2 along its x axis (b = 40 mm by default). No learned depth, no extra sensor.

Dense optical flow (DIS, OpenCV) from the truck- photo to the truck+ photo at the 1280 px working width; the flow
component along the calibrated truck direction is the disparity d, and Z = f_px * b / d. A pixel is trusted when the
forward and backward flows agree within 1 px, the flow off the truck direction is below 1.5 px and the patch has
texture; the rest is filled from the nearest trusted pixel, then a 9 px median. The map is given in the centre photo's
frame by shifting it half a disparity (the centre pose sits midway between the two).

Assumptions: the truck is a pure translation along the camera x axis (the arm's repeatability, about 0.1 mm, against a
40 mm baseline), f_px from the lens's reported focal length (no distortion model), a static scene between the photos.
Depth resolution: one pixel of disparity error is Z^2 / (f_px b), i.e. 0.18 m at 3 m and 7 mm at 0.6 m (35 mm lens).

    python experiments/real_depth_pair.py

Outputs: outputs/results/depth_pair.npy (H x 1280, metres), depth_pair_trusted.npy, depth_pair_centre.png,
depth_pair.json; outputs/figures/mb_depth_pair.pdf. The map shipped in data/real/ (used by default by every real
experiment) is this script's output.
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

WW = 1280


def gray8(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    im = cv2.resize(im, (WW, round(im.shape[0] * WW / im.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(im)          # the scene is dim: lift the shadows for matching


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(config.CALIB))
    ap.add_argument("--captures", default=str(config.CAPTURES), help="folder the photo paths are re-rooted under")
    ap.add_argument("--truck-mm", type=float, default=20.0, help="the +- offset blur_calib.py static used")
    a = ap.parse_args()
    cal = json.loads(Path(a.calib).read_text())

    def where(p):
        p = Path(p)
        return p if not a.captures else Path(a.captures) / p.parent.name / p.name

    gm, gp, g0 = (gray8(where(cal["static"][k]["jpg"])) for k in ("truck-", "truck+")), None, None
    gm, gp = list(gm)
    g0 = gray8(where(cal["centre_jpg"]))
    h = gm.shape[0]
    b = 2e-3 * a.truck_mm
    u = np.array(cal["px_per_m"], float)                     # content shift per metre of truck (px/m), measured
    u /= np.linalg.norm(u)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    fwd, bwd = dis.calc(gm, gp, None), dis.calc(gp, gm, None)
    xx, yy = np.meshgrid(np.arange(WW, dtype=np.float32), np.arange(h, dtype=np.float32))
    back = cv2.remap(bwd, xx + fwd[..., 0], yy + fwd[..., 1], cv2.INTER_LINEAR)
    fb = np.linalg.norm(fwd + back, axis=2)
    d = fwd @ u                                              # disparity along the truck direction (px)
    off = np.abs(fwd @ np.array([-u[1], u[0]]))
    gx, gy = cv2.Sobel(gm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gm, cv2.CV_32F, 0, 1, ksize=3)
    tex = cv2.boxFilter(gx * gx + gy * gy, -1, (21, 21))
    ok = (fb < 1.0) & (off < 1.5) & (d > 2.0) & (tex > np.percentile(tex, 35))
    z = np.where(ok, cal["f_px"] * b / np.maximum(d, 1e-3), 0).astype(np.float32)
    # into the centre frame: the centre photo sees a point half a disparity along u from where truck- sees it
    zc = cv2.remap(z, (xx - 0.5 * d * u[0]).astype(np.float32), (yy - 0.5 * d * u[1]).astype(np.float32), cv2.INTER_NEAREST)
    okc = zc > 0
    idx = cv2.distanceTransformWithLabels((~okc).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    lut = np.zeros(idx.max() + 1, np.float32)
    lut[idx[okc]] = zc[okc]
    zf = cv2.medianBlur(lut[idx], 5)
    zf = cv2.blur(zf, (9, 9))
    np.save(config.RES / "depth_pair.npy", zf)
    np.save(config.RES / "depth_pair_trusted.npy", np.where(okc, zc, np.nan).astype(np.float32))   # for experiments/real_measure_figure.py
    cv2.imwrite(str(config.RES / "depth_pair_centre.png"), g0)
    q = np.percentile(zc[okc], [5, 25, 50, 75, 95])
    info = dict(valid_frac=float(okc.mean()), z_percentiles_m=q.round(3).tolist(), baseline_m=b, f_px=cal["f_px"], plane_z_m=cal.get("z_m"),
                disparity_px_median=float(np.median(d[ok])), fb_median_px=float(np.median(fb)), truck_minus=str(cal["static"]["truck-"]["jpg"]),
                truck_plus=str(cal["static"]["truck+"]["jpg"]))
    json.dump(info, open(config.RES / "depth_pair.json", "w"), indent=1)
    print(f"depth from the truck pair (baseline {1e3 * b:.0f} mm, f {cal['f_px']:.0f} px): {100 * okc.mean():.0f}% of pixels trusted, "
          f"Z 5/25/50/75/95% = {q.round(2).tolist()} m; one-plane calibration gave {cal.get('z_m', float('nan')):.2f} m")

    mb_style.apply()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    axs[0].imshow(g0, cmap="gray"); axs[0].set_title("(a) sharp photo at the centre pose", fontsize=8, loc="left", pad=3)
    lo, hi = float(q[0]) * 0.9, float(q[-1]) * 1.1
    im = axs[1].imshow(np.where(okc, zc, np.nan), cmap="viridis_r", vmin=lo, vmax=hi)
    axs[1].set_title(f"(b) depth from the robot's {1e3 * b:.0f} mm truck pair (trusted pixels)", fontsize=8, loc="left", pad=3)
    for ax in axs:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.02); cb.set_label("Z (m)", labelpad=2); cb.ax.tick_params(length=2, pad=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(config.FIG / "mb_depth_pair.pdf", dpi=300); plt.close(fig)
    print("wrote", config.RES / "depth_pair.npy", config.FIG / "mb_depth_pair.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
