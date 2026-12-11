"""Raster images used by the two drawn figures (Fig. 1 overview, Fig. 2 method and result), written to figures_src/assets/.

    python figures_src/make_assets.py

From the shipped data: the rig photo, the robot's depth map, one real 1/8 s photo with its measured blur vectors,
one patch of it and that patch's cepstrum, and the twist numbers drawn as bars (assets/twist.tex).
The three application thumbnails (deblur, burst, bokeh) are crops of the report's result figures and are shipped as is.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blurtwist import config, twist as P  # noqa: E402
from blurtwist.kinematics import Arm  # noqa: E402
from blurtwist.real import SENSOR_MM, WW, estimate, load_linear, log_twist, set_camera  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets"
TRIAL = config.CAPTURES / "blur" / "all_motion" / "145927_mix5_1-8_r0.json"
ORANGE, GREY = (230, 159, 0), (140, 140, 140)       # Okabe-Ito orange, as in the plots (blurtwist/style.py)


def disp(x):
    return (255 * P.tonemap(x, 1.0)).astype(np.uint8)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    # rig photo (square crop around the arm and camera)
    rig = Image.open(config.ASSETS_IN / "photos" / "real_rig_photo.jpg").convert("RGB")
    w, h = rig.size
    rig.crop((0, int(0.04 * h), w, int(0.04 * h) + int(w * 0.75))).resize((800, 600), Image.LANCZOS).save(OUT / "rig.jpg", quality=88)

    # robot stereo depth, shaded exactly as in Fig. 3 (style.DEPTH_CMAP over the 0.9 x 5th to 1.1 x 95th percentile)
    import matplotlib
    Z = np.load(config.DEPTH)
    q = json.loads((config.REAL / "depth_pair.json").read_text())["z_percentiles_m"]
    t = np.clip((Z - 0.9 * q[0]) / (1.1 * q[-1] - 0.9 * q[0]), 0, 1)
    from blurtwist import style
    rgb = (255 * matplotlib.colormaps[style.DEPTH_CMAP](t)[..., :3]).astype(np.uint8)
    Image.fromarray(rgb).resize((640, 427), Image.LANCZOS).save(OUT / "depth.jpg", quality=88)

    # one real photo, its blur vectors (orange: inliers; light grey: rejected), the twist vs the robot's
    rec = json.loads(TRIAL.read_text()); cal = json.loads(config.CALIB.read_text())
    jpg = next(x for x in rec["photo"]["files"] if x.lower().endswith(".jpg"))
    img = load_linear(config.CAPTURES / rec["photo"]["day"] / jpg)
    set_camera(img.shape[0], cal["focal_mm"] / SENSOR_MM * WW)
    r = estimate(img, rec["tau"], Z.astype(float))
    o, est, inl = r["obs"], r["full"]["est"], r["full"]["inl"]
    arm = Arm(); arm.F_T_EE = np.array(json.loads((TRIAL.parent / "session.json").read_text())["F_T_CAM"])
    gt, _ = log_twist(arm, rec, rec["t_fire"] + cal["lead_s"], rec["tau"], cal.get("pupil_z_m", 0.0))
    est = est if est @ gt >= 0 else -est
    Image.fromarray(disp(img)).save(OUT / "photo.jpg", quality=88)
    for name, show_out in (("photo_vectors.jpg", False), ("photo_fit.jpg", True)):
        im = Image.fromarray(disp(img)); d = ImageDraw.Draw(im)
        for i in range(len(o)):
            if not (inl[i] or show_out):
                continue
            c, v = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY]), o[i, 2:4] / 2
            d.line([tuple(c - v), tuple(c + v)], fill=ORANGE if inl[i] else GREY, width=7, joint="curve")
        im.save(OUT / name, quality=88)
    # result: measured streaks (orange) over the streaks the robot's twist and depth predict (white)
    pr = rec["tau"] * P.jac(o[:, 0], o[:, 1], o[:, 4]) @ gt
    im = Image.fromarray(disp(img)); d = ImageDraw.Draw(im)
    for i in np.flatnonzero(inl):
        c = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY])
        d.line([tuple(c - pr[i] / 2), tuple(c + pr[i] / 2)], fill=(255, 255, 255), width=17, joint="curve")
    for i in np.flatnonzero(inl):
        c, v = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY]), o[i, 2:4] / 2
        d.line([tuple(c - v), tuple(c + v)], fill=ORANGE, width=8, joint="curve")
    im.save(OUT / "photo_robot.jpg", quality=88)

    # one confident patch (bright, textured, inlier), at the pyramid scale it was measured at, and its cepstrum
    lum = np.array([img[max(int(q[1] + P.CY) - 32, 0):int(q[1] + P.CY) + 32, max(int(q[0] + P.CX) - 32, 0):int(q[0] + P.CX) + 32].mean() for q in o])
    onbox = (o[:, 0] + P.CX > 250) & (o[:, 0] + P.CX < 580) & (o[:, 1] + P.CY > 455) & (o[:, 1] + P.CY < 725)   # the cereal box
    k = int(np.argmax(o[:, 5] * inl * lum * (onbox + 0.05)))
    s = int(o[k, 6]); n = P.PATCH
    x0, y0 = int(o[k, 0] + P.CX - n * s / 2 + 0.5), int(o[k, 1] + P.CY - n * s / 2 + 0.5)
    p = img[y0:y0 + n * s, x0:x0 + n * s].reshape(n, s, n, s, 3).mean((1, 3))
    Image.fromarray(disp(p)).resize((512, 512), Image.LANCZOS).save(OUT / "patch.jpg", quality=90)
    win = np.hanning(n)
    g = (p.mean(-1) - p.mean()) * np.outer(win, win)
    Pw = np.abs(np.fft.fft2(g)) ** 2
    C = np.fft.fftshift(np.real(np.fft.ifft2(np.log(Pw + 1e-3 * Pw.mean() + 1e-20))))
    R = 24; c = n // 2
    Cc = -C[c - R:c + R + 1, c - R:c + R + 1]; Cc[R - 1:R + 2, R - 1:R + 2] = 0
    from scipy.ndimage import gaussian_filter
    Cc = gaussian_filter(Cc, 0.8)
    lo, hi = np.percentile(Cc, 96), np.percentile(Cc, 99.9)
    neg = np.clip((Cc - lo) / (hi - lo), 0, 1)                         # the dips (negative peaks), in blue
    blue, white = np.array([0, 113, 227]), np.array([250, 250, 252])
    rgb = (white + (blue - white) * neg[..., None]).astype(np.uint8)
    Image.fromarray(rgb).resize((512, 512), Image.NEAREST).save(OUT / "cepstrum.png")

    # numbers for the TikZ drawings
    dx, dy = o[k, 2] / s, o[k, 3] / s
    tex = ["% written by figures_src/make_assets.py",
           f"\\def\\cepdx{{{dx / (2 * R + 1):.4f}}}\\def\\cepdy{{{dy / (2 * R + 1):.4f}}}  % streak / cepstrum crop width",
           f"\\def\\ninl{{{int(inl.sum())}}}\\def\\npatch{{{len(o)}}}"]
    for lbl, x in (("est", est), ("gt", gt)):
        s = np.r_[x[:3] / 0.1, np.rad2deg(x[3:]) / 10.0]                 # 100 mm/s and 10 deg/s = 1
        tex.append(f"\\def\\tw{lbl}{{{','.join(f'{v:.3f}' for v in s)}}}")
    ew = np.rad2deg(np.linalg.norm(est[3:] - gt[3:])); ev = 1e3 * np.linalg.norm(est[:3] - gt[:3])
    tex.append(f"\\def\\errw{{{ew:.1f}}}\\def\\errv{{{ev:.0f}}}")
    (OUT / "numbers.tex").write_text("\n".join(tex) + "\n")
    print("wrote", OUT, "| twist error", f"{ew:.2f} deg/s, {ev:.1f} mm/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
