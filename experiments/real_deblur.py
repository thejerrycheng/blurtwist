"""Non-blind deblurring of real frames with the blur the robot actually executed (paper Table "bench" (b), Figs.
"real deblur" and "deblur gallery"; the method is in blurtwist/deblur.py).

The constant-twist box model (straight, uniform streaks, "Ours (A)") is only an approximation of a real exposure: a
1/4 s exposure inside a 1 s minimum-jerk move sees the speed change by tens of percent, and the shutter opens a lag after
the request that varies by +-10 ms. "Ours (B)" builds the blur operator from the logged trajectory instead (K = 24
poses over the exposure, per-pixel displacements from the stereo depth).

Exposure timing per frame ("reference" mode, the paper's): the lag offset delta in [-60, +60] ms (10 ms steps) at which
the rest frame, re-blurred along the logged path, best matches the photo (normalised cross-correlation over the box
region). Frames whose timing is not resolved (NCC < 0.95 or delta at the edge) are skipped. This does not use the
deblurred result.

Evaluated on the box region against the sharp frame the same session took at rest at the centre pose (moved to the
mid-exposure pose with the robot's poses and depth, shifted by template matching, tone-matched, then registered to each
result by an ECC homography): PSNR, SSIM, GMSD, detail (Laplacian variance). NAFNet (GoPro) outputs from
baselines/run_nafnet.py are scored the same way when present. Frames whose reference differs from the calibration
photo in the box region (someone moved there) are skipped.

    python experiments/real_deblur.py                              # the paper's run: merged_sweep + 20261130_150219
    python experiments/real_deblur.py SESSION [SESSION ...] [--tags a,b] [--nafnet DIR]
Outputs: outputs/results/mb_real_deblur.json, outputs/assets/deblur_gallery/*.jpg (crops for report_grids.py),
outputs/figures/mb_real_deblur_example.pdf. About 15 min for the paper's run (42 frames).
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
from blurtwist import twist as P  # noqa: E402
from blurtwist import real as RB  # noqa: E402
from blurtwist import imaging as RS  # noqa: E402
from blurtwist.deblur import displacements, gmsd, joint_log, lin_to_srgb, load, measured_blur, poses, register, rl_tv  # noqa: E402
from blurtwist.kinematics import Arm  # noqa: E402

WW = RB.WW
GALLERY = config.ASSETS / "deblur_gallery"


def nafnet_roi(d: Path, stem: str, roi):
    """NAFNet output for this photo, cropped to `roi`: a full-size output <stem>.png, or a crop saved for exactly this
    region (the shipped data/real/nafnet_roi, whose roi.json records the region). None if there is no output."""
    f = d / (stem + ".png")
    if not f.exists():
        return None
    meta = d / "roi.json"
    if meta.exists():
        crop = json.loads(meta.read_text())["crop"]
        if list(crop) != list(roi):
            raise SystemExit(f"{d} holds crops of region {crop}, not {roi}")
        return load_crop(f)
    ry, rx, rh, rw = roi
    return load(f)[ry:ry + rh, rx:rx + rw]


def load_crop(path):
    """A crop already at the working scale, in linear sRGB (no resize)."""
    from blurtwist.deblur import srgb_to_lin
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return srgb_to_lin(im[:, :, ::-1].astype(np.float64) / 255.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", default=[config.SES_SWEEP, config.SES_LONG], help="session names under data/real/captures/blur, or folders")
    ap.add_argument("--captures", default=str(config.CAPTURES)); ap.add_argument("--calib", default=str(config.CALIB)); ap.add_argument("--depth", default=str(config.DEPTH))
    ap.add_argument("--nafnet", default=str(config.NAFNET_DIR), help="NAFNet outputs (baselines/run_nafnet.py); '' to leave the baseline out")
    ap.add_argument("--tags", default=None); ap.add_argument("--show", default=None)
    ap.add_argument("--crop", default=config.CROP, help="box region y0,x0,h,w at the working size")
    ap.add_argument("--min-px", type=float, default=10.0, help="skip frames with less blur on the box region (px)"); ap.add_argument("--iters", type=int, default=60); ap.add_argument("--lam", type=float, default=0.002)
    ap.add_argument("--no-refine", action="store_true", help="use the calibrated lag as is")
    ap.add_argument("--scale-from", choices=["none", "cepstrum", "sparsity"], default="none")
    ap.add_argument("--timing", choices=["cepstrum", "reference"], default="reference", help="per-frame exposure timing: from the cepstral blur, or from the rest frame")
    ap.add_argument("--max-change", type=float, default=0.2)
    ap.add_argument("--out", default="mb_real_deblur")
    a = ap.parse_args()
    caps = Path(a.captures); cal = json.loads(Path(a.calib).read_text())
    zmap = np.load(a.depth).astype(float)
    roi = [int(v) for v in a.crop.split(",")]
    ry, rx, rh, rw = roi
    rows, shows = [], {}
    want = set(a.tags.split(",")) if a.tags else None
    GALLERY.mkdir(parents=True, exist_ok=True)
    for ses in (Path(s) if Path(s).is_dir() else config.CAPTURES / "blur" / s for s in a.sessions):
        meta = json.loads((ses / "session.json").read_text())
        arm = Arm(); arm.F_T_EE = np.array(meta["F_T_CAM"])
        for f in sorted(ses.glob("*_r*.json")):
            rec = json.loads(f.read_text())
            if want and rec["tag"] not in want:
                continue
            ph = rec.get("photo")
            if not ph or not rec.get("t_fire"):
                continue
            jpg = caps / ph["day"] / ph["files"][0]
            base = rec["twist"][2:] if rec["twist"].startswith("r_") else rec["twist"]
            sharp_f = RS.find_photo(caps, f"{rec['twist']}_sharp", after=jpg) or RS.find_photo(caps, f"{base}_sharp", after=jpg)
            if sharp_f is None:
                continue
            change = RS.scene_change_one(caps, cal, sharp_f, roi)
            if change > a.max_change:
                print(f"  {rec['tag']:20s} reference changed in {100 * change:.0f}% of the box region; skipped"); continue
            B = load(jpg); S = load(sharp_f)
            h = B.shape[0]
            f_px = cal["focal_mm"] / RB.SENSOR_MM * WW
            RB.set_camera(h, f_px)
            cx, cy = P.CX, P.CY
            tau = rec["tau"]
            t_log, q_log = joint_log(rec)
            t0 = rec["t_fire"] + cal["lead_s"]
            if not (t_log[0] <= t0 - 0.03 and t0 + tau + 0.03 <= t_log[-1]):
                print(f"  {rec['tag']:20s} the log does not cover the exposure; skipped"); continue
            K = 24
            def disp(delta, win):
                ts = np.linspace(t0 + delta, t0 + delta + tau, K)
                return displacements(poses(arm, t_log, q_log, ts, cal.get("pupil_z_m", 0.0)), zmap, f_px, cx, cy, win)
            # timing refinement: predicted vs cepstral blur in the box region
            box = (slice(ry, ry + rh), slice(rx, rx + rw))
            D0 = disp(0.0, box)
            blur_box = float(np.median(np.hypot(D0[-1][0] - D0[0][0], D0[-1][1] - D0[0][1])))
            if blur_box < a.min_px:
                print(f"  {rec['tag']:20s} blur on the box {blur_box:.1f} px; skipped"); continue
            delta, fit = 0.0, None
            Tc = arm.fk(np.array(meta["q_c"]))
            offp = np.eye(4); offp[2, 3] = cal.get("pupil_z_m", 0.0); Tc = Tc @ offp
            M0 = int(np.ceil(blur_box * 1.3)) + 24
            sw = (slice(max(ry - M0, 0), min(ry + rh + M0, h)), slice(max(rx - M0, 0), min(rx + rw + M0, WW)))
            ys_, xs_ = np.mgrid[sw].astype(np.float64)
            Xw = np.stack([(xs_ - cx) * zmap[sw] / f_px, (ys_ - cy) * zmap[sw] / f_px, zmap[sw]], -1)
            def seen_from(T):                              # the sharp rest frame as the camera would see it from pose T (window)
                Mc = np.linalg.inv(Tc) @ T
                Xc = Xw @ Mc[:3, :3].T + Mc[:3, 3]
                return RS.warp(S, f_px * Xc[..., 0] / Xc[..., 2] + cx, f_px * Xc[..., 1] / Xc[..., 2] + cy)
            if a.timing == "reference":
                # exposure timing from the rest frame: the lag at which the rest frame, re-blurred along the logged path,
                # best matches the photo (normalised cross-correlation over the box region). A calibration, like the lag
                # calibration (paper Sec. 3.4), but per frame; it does not use the deblurred result.
                bb = (slice(ry - sw[0].start, ry - sw[0].start + rh), slice(rx - sw[1].start, rx - sw[1].start + rw))
                tgt = RS.tm(B[ry:ry + rh, rx:rx + rw]).mean(-1).ravel(); tgt = (tgt - tgt.mean()) / tgt.std()
                best = None
                for d in np.arange(-0.06, 0.0601, 0.01):
                    if not (t_log[0] <= t0 + d and t0 + d + tau <= t_log[-1]):
                        continue
                    Ts = poses(arm, t_log, q_log, np.linspace(t0 + d, t0 + d + tau, 8), cal.get("pupil_z_m", 0.0))
                    sim = np.mean([seen_from(T) for T in Ts], 0)
                    v = RS.tm(sim[bb]).mean(-1).ravel(); v = (v - v.mean()) / v.std()
                    c = float(np.mean(v * tgt))
                    if best is None or c > best[0]:
                        best = (c, d)
                fit, delta = best
                if fit < 0.95 or abs(delta) >= 0.06 - 1e-9:        # timing not resolved: the rest frame cannot explain the photo
                    print(f"  {rec['tag']:20s} exposure timing unresolved (best offset {1e3 * delta:+.0f} ms, ncc {fit:.2f}); skipped"); continue
            elif not a.no_refine:
                m = measured_blur(B, zmap, tau, roi)
                if len(m) >= 3:
                    best = None
                    for d in np.arange(-0.025, 0.0251, 0.005):
                        ts = np.linspace(t0 + d, t0 + d + tau, 2)
                        Ts = poses(arm, t_log, q_log, ts, cal.get("pupil_z_m", 0.0))
                        err = []
                        for x, y, mdx, mdy in m:
                            xi, yi = int(round(x)), int(round(y))
                            pd = displacements(Ts, zmap, f_px, cx, cy, (slice(yi, yi + 1), slice(xi, xi + 1)))
                            px, py = pd[-1][0][0, 0] - pd[0][0][0, 0], pd[-1][1][0, 0] - pd[0][1][0, 0]
                            err.append(min(np.hypot(px - mdx, py - mdy), np.hypot(px + mdx, py + mdy)))
                        e = float(np.median(err))
                        if best is None or e < best[0]:
                            best = (e, d)
                    fit, delta = best
            M = int(np.ceil(blur_box * 1.3)) + 24
            wy0, wx0, wy1, wx1 = max(ry - M, 0), max(rx - M, 0), min(ry + rh + M, h), min(rx + rw + M, WW)
            win = (slice(wy0, wy1), slice(wx0, wx1))
            cut = lambda im: im[ry - wy0:ry - wy0 + rh, rx - wx0:rx - wx0 + rw]  # noqa: E731
            D = disp(delta, win)
            def nsm(L):                                   # normalised sparsity of the gradients (Krishnan et al. 2011): lower = sharper
                g = RS.tm(cut(L)).mean(-1)
                gx, gy = np.diff(g, axis=1), np.diff(g, axis=0)
                return float((np.abs(gx).sum() + np.abs(gy).sum()) / np.sqrt((gx ** 2).sum() + (gy ** 2).sum()))
            scale = 1.0
            if a.scale_from == "cepstrum":
                # blur-length scale from the image: measured cepstral blur lengths in the box region against the lengths the
                # logged path predicts at the same pixels (absorbs focal-length and depth errors; no reference image used)
                m = measured_blur(B, zmap, tau, roi)
                rat = []
                for x, y, mdx, mdy in m:
                    xi, yi = int(round(x)) - wx0, int(round(y)) - wy0
                    if 0 <= yi < D[0][0].shape[0] and 0 <= xi < D[0][0].shape[1]:
                        px, py = D[-1][0][yi, xi] - D[0][0][yi, xi], D[-1][1][yi, xi] - D[0][1][yi, xi]
                        if np.hypot(px, py) > 4:
                            rat.append(np.hypot(mdx, mdy) / np.hypot(px, py))
                if len(rat) >= 3:
                    scale = float(np.clip(np.median(rat), 0.5, 1.5))
                D = [(scale * dx, scale * dy) for dx, dy in D]
            elif a.scale_from == "sparsity" and not a.no_refine:
                Bw = B[win]
                cand = []
                for sc in (0.7, 0.8, 0.9, 1.0, 1.1):
                    Ds = [(sc * dx, sc * dy) for dx, dy in D]
                    cand.append((nsm(rl_tv(Bw, Ds, 25, a.lam)), sc))
                scale = min(cand)[1]
                D = [(scale * dx, scale * dy) for dx, dy in D]
            Lr = rl_tv(B[win], D, a.iters, a.lam)
            # the same with the constant-twist box model (paper Sec. 3) for comparison
            gt, _ = RB.log_twist(arm, rec, t0, tau, cal.get("pupil_z_m", 0.0))
            ys, xs = np.mgrid[win[0], win[1]].astype(np.float64)
            dd = (tau * P.jac((xs - cx).ravel(), (ys - cy).ravel(), zmap[win].ravel()) @ gt).T
            Dbox = [(s * dd[0].reshape(xs.shape), s * dd[1].reshape(xs.shape)) for s in np.linspace(-0.5, 0.5, K)]
            Lb = rl_tv(B[win], Dbox, a.iters, a.lam)
            Bc = B[ry:ry + rh, rx:rx + rw]
            # the sharp frame was taken at rest at the centre pose; move it to the mid-exposure pose with the robot's poses
            # and the depth (the exposure is centred near, not exactly at, the centre pose), then refine by template matching
            Tmid = poses(arm, t_log, q_log, [t0 + delta + tau / 2], cal.get("pupil_z_m", 0.0))[0]
            Sm = S.copy(); Sm[sw] = seen_from(Tmid)
            R, sh, score = RS.roi_ref(Sm, B, roi)
            res = {"blurred": Bc, "ours": cut(Lr), "box_model": cut(Lb)}
            naf = nafnet_roi(Path(a.nafnet), jpg.stem, roi) if a.nafnet else None
            if naf is not None:
                res["nafnet"] = naf
            lap = lambda im: float(cv2.Laplacian(RS.tm(im).mean(-1).astype(np.float32), cv2.CV_32F).var())  # noqa: E731
            row = dict(tag=rec["tag"], jpg=jpg.name, session=ses.name, twist=rec["twist"], shutter=rec["shutter"], blur_box_px=blur_box, delta_ms=1e3 * delta, scale=scale,
                       fit_px=fit, ref_shift=sh, ref_match=score, scene_change=change)
            for k, v in res.items():
                Rk = register(R, v)
                row[f"psnr_{k}"], row[f"ssim_{k}"], row[f"lap_{k}"], row[f"gmsd_{k}"] = RS.psnr(v, Rk), RS.ssim(v, Rk), lap(v), gmsd(v, Rk)
            row["lap_sharp"] = lap(R)
            rows.append(row)
            shows[rec["tag"]] = dict(res, sharp=R)
            for k_, v_ in dict(res, sharp=R).items():               # every frame's crops, for the gallery figure
                cv2.imwrite(str(GALLERY / f"deblur_{ses.name}_{rec['tag']}_{k_}.jpg"), (lin_to_srgb(v_) * 255).round().astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  {rec['tag']:20s} blur {blur_box:5.1f} px, timing {1e3 * delta:+4.0f} ms (ncc {fit if fit is not None else float('nan'):.2f}), scale {scale:.1f} | PSNR / SSIM: blurred {row['psnr_blurred']:5.2f} / {row['ssim_blurred']:.3f}, "
                  f"ours {row['psnr_ours']:5.2f} / {row['ssim_ours']:.3f}, box model {row['psnr_box_model']:5.2f} / {row['ssim_box_model']:.3f}"
                  + (f", NAFNet {row['psnr_nafnet']:5.2f} / {row['ssim_nafnet']:.3f}" if "nafnet" in res else ""), flush=True)
    if not rows:
        print("no usable frame"); return 1
    g = lambda k: float(np.median([r[k] for r in rows if k in r]))  # noqa: E731
    print(f"n {len(rows)} | median PSNR blurred {g('psnr_blurred'):.2f}, ours {g('psnr_ours'):.2f}, box model {g('psnr_box_model'):.2f}"
          + (f", NAFNet {g('psnr_nafnet'):.2f}" if any('psnr_nafnet' in r for r in rows) else "")
          + f" | SSIM {g('ssim_blurred'):.3f} / {g('ssim_ours'):.3f} / {g('ssim_box_model'):.3f}" + (f" / {g('ssim_nafnet'):.3f}" if any('ssim_nafnet' in r for r in rows) else "")
          + f" | ours better than blurred in {sum(r['psnr_ours'] > r['psnr_blurred'] for r in rows)}/{len(rows)}")
    json.dump(dict(roi=roi, iters=a.iters, lam=a.lam, rows=rows), open(config.RES / f"{a.out}.json", "w"), indent=1)
    tag = a.show if a.show in shows else max(rows, key=lambda r: r["psnr_ours"] - r["psnr_blurred"])["tag"]
    sv = shows[tag]; r0 = next(r for r in rows if r["tag"] == tag)
    mb_style.apply()
    cols = [("blurred", f"(a) real photo, {r0['shutter']} s"), ("ours", "(b) ours (B): logged path"), ("box_model", "(c) ours (A): constant twist")]
    if "nafnet" in sv:
        cols.append(("nafnet", "(d) NAFNet [blind]"))
    cols.append(("sharp", f"({'e' if 'nafnet' in sv else 'd'}) at rest, 1/30 s"))
    fig, axs = plt.subplots(1, len(cols), figsize=(7.0, 1.75))
    for ax, (k, t) in zip(axs, cols):
        ax.imshow(lin_to_srgb(sv[k])); ax.set_title(t, fontsize=8, loc="left", pad=2); ax.axis("off")
        if k in ("blurred", "ours", "box_model", "nafnet"):
            ax.text(0.02, 0.03, f"{r0['psnr_' + k]:.1f} dB", transform=ax.transAxes, fontsize=6.5, color="w", bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(config.FIG / f"{a.out}_example.pdf", dpi=300); plt.close(fig)
    print("wrote", f"outputs/results/{a.out}.json, outputs/figures/{a.out}_example.pdf (shown: {tag})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
