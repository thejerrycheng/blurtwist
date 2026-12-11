"""Low-light burst merged with the robot's poses (paper Table "bench" (c), Fig. "Shooting in the dark",
macros Bn* in mb_real_app_numbers.tex).

Nine 1/2000 s frames, two stops under, each from a pose jittered by up to 5 mm and 0.7 deg (robot/blur_capture.py
--burst), then a 1/4 s frame at rest as the reference. The frames are merged (averaged) in the first frame's view after
  (a) one global shift per frame (template matching of the region),
  (b) HDR+-style tile alignment (Hasinoff et al. 2016; blurtwist/imaging.py: tile_align, our single-scale version),
  (c) ours: reprojection with the robot's logged camera poses and the stereo depth, no image alignment at all.
Evaluated at the sensor's full resolution on the static foreground region (--crop at the working size, scaled to full
size): PSNR / SSIM against the clean frame (tone-matched), and fine-scale noise.

NEEDS THE FULL-RESOLUTION JPEGs (data/real/originals/20261130/*.jpg, not shipped; see the README). Without them the
script says so and exits; the tables then use the shipped reference results.

    python experiments/real_burst.py                 # both bursts of the paper (A: 20261130_150612, B: 20261130_155603)
    python experiments/real_burst.py SESSION [--suffix _x]
Outputs: outputs/results/mb_real_show_burst_native{,_b}.json, outputs/figures/mb_real_burst_native{,_b}.pdf.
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
from blurtwist import real as RB  # noqa: E402
from blurtwist.imaging import psnr, ssim, tile_align, tm, tone_to, warp  # noqa: E402

WW = RB.WW


def missing_originals(ses, orig):
    b = json.loads((ses / "burst.json").read_text())
    need = [orig / f["photo"]["day"] / next(x for x in f["photo"]["files"] if x.lower().endswith(".jpg")) for f in b["frames"] if f.get("photo")]
    need.append(orig / b["clean"]["day"] / next(x for x in b["clean"]["files"] if x.lower().endswith(".jpg")))
    return [p for p in need if not p.exists()]


def burst_native(a) -> int:
    """The burst at the sensor's own resolution on the static foreground region (--crop, given at the working size, is
    scaled to full-size pixels): the 1280 px working copies average 6 x 6 pixels and hide the noise a short exposure
    leaves. Same comparison as `burst`; the depth map is resized to full size."""
    ses = config.CAPTURES / "blur" / a.session if not Path(a.session).is_dir() else Path(a.session)
    cal = json.loads(Path(a.calib).read_text())
    zmap = np.load(a.depth).astype(float) if a.depth else None
    b = json.loads((ses / "burst.json").read_text())
    fr = [f for f in b["frames"] if f.get("photo")]
    orig = Path(a.originals)
    jpg = lambda ph: orig / ph["day"] / next(x for x in ph["files"] if x.lower().endswith(".jpg"))  # noqa: E731
    lin = lambda f: (cv2.imread(str(f), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float64) / 255.0) ** 2.2  # noqa: E731
    imgs = [lin(jpg(f["photo"])) for f in fr]
    clean = lin(jpg(b["clean"]))
    Hn, Wn = imgs[0].shape[:2]
    k = Wn / WW
    y0, x0, ch, cw = [int(round(int(v) * k)) for v in a.crop.split(",")]
    f_px = cal["focal_mm"] / RB.SENSOR_MM * Wn
    cx, cy = (Wn - 1) / 2, (Hn - 1) / 2
    Zf = cv2.resize(zmap.astype(np.float32), (Wn, Hn), interpolation=cv2.INTER_LINEAR).astype(float) if zmap is not None else np.full((Hn, Wn), cal["z_m"])
    yy, xx = np.mgrid[y0:y0 + ch, x0:x0 + cw].astype(np.float64)
    Z = Zf[y0:y0 + ch, x0:x0 + cw]
    off = np.eye(4); off[2, 3] = cal.get("pupil_z_m", 0.0)
    T = [np.array(f["T_base_cam"]) @ off for f in fr]
    X = np.stack([(xx - cx) * Z / f_px, (yy - cy) * Z / f_px, Z], -1)
    ref = imgs[0][y0:y0 + ch, x0:x0 + cw]
    rob, img_al, epe, hdr = [], [], [], []
    for i in range(1, len(fr)):
        M = np.linalg.inv(T[i]) @ T[0]
        Xk = X @ M[:3, :3].T + M[:3, 3]
        sx, sy = f_px * Xk[..., 0] / Xk[..., 2] + cx, f_px * Xk[..., 1] / Xk[..., 2] + cy
        rob.append(warp(imgs[i], sx, sy))
        # image alignment: one shift for the region, by phase correlation of the frame's region against the reference's
        m = 160
        big = imgs[i][y0 - m:y0 + ch + m, x0 - m:x0 + cw + m]
        g = lambda x: cv2.GaussianBlur(tm(x).mean(-1).astype(np.float32), (0, 0), 3.0)  # noqa: E731
        res = cv2.matchTemplate(g(big), g(ref), cv2.TM_CCOEFF_NORMED)
        _, _, _, (ix, iy) = cv2.minMaxLoc(res)
        dx, dy = ix - m, iy - m
        img_al.append(warp(imgs[i], xx + dx, yy + dy))
        hdr.append(warp(imgs[i], *tile_align(ref, imgs[i], y0, x0, ch, cw, dx, dy)))
        epe.append(float(np.median(np.hypot(sx - xx - dx, sy - yy - dy))))
    m_rob, m_img, m_hdr = np.mean([ref] + rob, 0), np.mean([ref] + img_al, 0), np.mean([ref] + hdr, 0)
    C = clean[y0:y0 + ch, x0:x0 + cw]
    Ct = tone_to(C, m_rob)                                       # the clean frame brought to the burst's level
    row = {k_: psnr(v, Ct) for k_, v in dict(single=ref, image=m_img, robot=m_rob, hdrplus=m_hdr).items()}
    row.update({"ssim_" + k_: ssim(v, Ct) for k_, v in dict(single=ref, image=m_img, robot=m_rob, hdrplus=m_hdr).items()})
    noise = lambda x: float(np.std(tm(x) - cv2.GaussianBlur(tm(x), (0, 0), 2.0)))  # noqa: E731
    row.update({"noise_" + k_: noise(v) for k_, v in dict(single=ref, image=m_img, robot=m_rob, clean=Ct).items()})
    row.update(n=len(imgs), epe_px_native=float(np.median(epe)), crop_native=[y0, x0, ch, cw], burst_shutter=b["shutter"], clean_shutter=b["clean_shutter"])
    print(f"burst, full resolution, box region {cw}x{ch} px: PSNR vs the clean frame: one frame {row['single']:.2f} dB, {len(imgs)} frames by image shift {row['image']:.2f} dB, "
          f"by tile alignment (HDR+) {row['hdrplus']:.2f} dB, by robot poses + depth {row['robot']:.2f} dB | SSIM {row['ssim_single']:.3f} / {row['ssim_image']:.3f} / {row['ssim_hdrplus']:.3f} / {row['ssim_robot']:.3f} | fine-scale noise (display units) {row['noise_single']:.4f} / {row['noise_image']:.4f} / {row['noise_robot']:.4f}, clean {row['noise_clean']:.4f}"
          f" | robot warp vs image shift: median {row['epe_px_native']:.1f} px apart")
    json.dump(dict(session=ses.name, **row), open(config.RES / f"mb_real_show_burst_native{a.suffix}.json", "w"), indent=1)
    gain = 0.45 / max(float(np.median(tm(Ct))), 1e-3)            # one display gain for all panels
    show = lambda x: np.clip(tm(x) * gain, 0, 1) ** 2.2          # noqa: E731
    mb_style.apply()
    zy, zx, zh, zw = ch // 4, cw // 6, ch // 2, cw // 2            # a 1:1 detail of the label
    gap = 0.04; pw = (7.0 - 4 * gap) / 5; ph = pw * zh / zw         # panels sized to the crop: no blank band
    fig = plt.figure(figsize=(7.0, ph + 0.2))
    axs = [fig.add_axes([i * (pw + gap) / 7.0, 0, pw / 7.0, ph / (ph + 0.2)]) for i in range(5)]
    for ax, (im, t) in zip(axs, [(ref, f"(a) 1 frame, {b['shutter']} s"), (m_img, "(b) global shift"), (m_hdr, "(c) HDR+ tiles"),
                                 (m_rob, "(d) ours: robot poses"), (Ct, f"(e) 1 frame, {b['clean_shutter']} s")]):
        ax.imshow(tm(show(im))[zy:zy + zh, zx:zx + zw]); ax.set_title(t, fontsize=8, loc="left", pad=2); ax.axis("off")
    fig.savefig(config.FIG / f"mb_real_burst_native{a.suffix}.pdf", dpi=300); plt.close(fig)
    print(f"wrote outputs/results/mb_real_show_burst_native{a.suffix}.json, outputs/figures/mb_real_burst_native{a.suffix}.pdf")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", default=None, help="burst session (default: both bursts of the paper)")
    ap.add_argument("--calib", default=str(config.CALIB)); ap.add_argument("--depth", default=str(config.DEPTH))
    ap.add_argument("--originals", default=str(config.ORIGINALS), help="folder holding <day>/<full-size photo>")
    ap.add_argument("--suffix", default="", help="appended to the output names")
    ap.add_argument("--crop", default=config.CROP, help="static foreground region y0,x0,h,w at the working size")
    a = ap.parse_args()
    runs = [(a.session, a.suffix)] if a.session else [(config.SES_BURST_A, ""), (config.SES_BURST_B, "_b")]
    for ses_name, suffix in runs:
        ses = config.CAPTURES / "blur" / ses_name if not Path(ses_name).is_dir() else Path(ses_name)
        miss = missing_originals(ses, Path(a.originals))
        if miss:
            print(f"burst {ses.name}: {len(miss)} full-resolution JPEGs missing from {a.originals} (e.g. {miss[0].name}); skipped. "
                  "The burst needs the originals (README: data). The tables use the shipped reference result instead.")
            continue
        a.session, a.suffix = ses_name, suffix
        burst_native(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
