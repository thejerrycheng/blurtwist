"""Time offset between the robot log and the camera's exposure, per frame (paper Fig. "measure" (c, d), macros Sy* in
mb_real_app_numbers.tex).

For a blurred photo B with exposure tau, the sharp frame the same session took at rest (S) is moved along the logged
camera path with the robot stereo depth, averaged over the exposure window [t_req + lag + delta, + tau], and compared
with B on the box region in the gradient domain (normalised cross-correlation of the x and y gradients of the display
luminance, so that the comparison is decided by the streak structure and not by the region's mean colour). The offset
delta is scanned from -400 to +400 ms in 10 ms steps, then refined in 2 ms steps around the best.

Answers: is there a systematic offset beyond the lag calibrated at 1/250 s (robot/blur_calib.py lag), does it depend
on the shutter time, and how sharp is the optimum (how well-determined the timing is).

    python experiments/real_sync.py                    # the paper's sessions (20261130_150219, merged_sweep) and trials
    python experiments/real_sync.py SESSION [SESSION ...] [--tags a,b]
Outputs: outputs/results/mb_real_sync.json, outputs/figures/mb_real_sync.pdf. About 15 min for the paper's sessions.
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
from blurtwist import imaging as RS  # noqa: E402
from blurtwist import deblur as RD  # noqa: E402
from blurtwist.kinematics import Arm  # noqa: E402

WW = RB.WW
# the trials of the paper's timing check: mixed moves, pans, tilts and trucks from 1/15 s to 1/2 s
PAPER_TAGS = "mix2_5-10_r0,pan_1-4_r0,tilt_1-4_r0,truck_5-10_r0,mix2_1-15_r0,mix2_1-8_r0,mix3_1-15_r0,mix3_1-8_r0,mix5_1-8_r0"


def grad_ncc(a, b):
    ga = [cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)]
    gb = [cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)]
    x = np.concatenate([g.ravel() for g in ga]); y = np.concatenate([g.ravel() for g in gb])
    x = x - x.mean(); y = y - y.mean()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", default=[config.SES_LONG, config.SES_SWEEP], help="session names under data/real/captures/blur, or folders")
    ap.add_argument("--captures", default=str(config.CAPTURES)); ap.add_argument("--calib", default=str(config.CALIB)); ap.add_argument("--depth", default=str(config.DEPTH))
    ap.add_argument("--crop", default=config.CROP); ap.add_argument("--min-px", type=float, default=6.0)
    ap.add_argument("--max-change", type=float, default=0.2); ap.add_argument("--tags", default=PAPER_TAGS, help="comma list of trial tags ('' for all)")
    a = ap.parse_args()
    caps = Path(a.captures); cal = json.loads(Path(a.calib).read_text())
    zmap = np.load(a.depth).astype(float)
    ry, rx, rh, rw = roi = [int(v) for v in a.crop.split(",")]
    want = set(a.tags.split(",")) if a.tags else None
    pupil = cal.get("pupil_z_m", 0.0)
    rows = []
    for ses in (Path(s) if Path(s).is_dir() else config.CAPTURES / "blur" / s for s in a.sessions):
        meta = json.loads((ses / "session.json").read_text())
        arm = Arm(); arm.F_T_EE = np.array(meta["F_T_CAM"])
        Tc = arm.fk(np.array(meta["q_c"])); off = np.eye(4); off[2, 3] = pupil; Tc = Tc @ off
        for f in sorted(ses.glob("*_r*.json")):
            rec = json.loads(f.read_text())
            if (want and rec["tag"] not in want) or not rec.get("photo") or not rec.get("t_fire"):
                continue
            jpg = caps / rec["photo"]["day"] / rec["photo"]["files"][0]
            base = rec["twist"][2:] if rec["twist"].startswith("r_") else rec["twist"]
            sf = RS.find_photo(caps, f"{rec['twist']}_sharp", after=jpg) or RS.find_photo(caps, f"{base}_sharp", after=jpg)
            if sf is None or RS.scene_change_one(caps, cal, sf, roi) > a.max_change:
                continue
            B, S = RD.load(jpg), RD.load(sf)
            h = B.shape[0]; f_px = cal["focal_mm"] / RB.SENSOR_MM * WW; cx, cy = (WW - 1) / 2, (h - 1) / 2
            tau = rec["tau"]; t_log, q_log = RD.joint_log(rec); t0 = rec["t_fire"] + cal["lead_s"]
            # window with a margin for the largest motion
            M = 120
            sw = (slice(max(ry - M, 0), min(ry + rh + M, h)), slice(max(rx - M, 0), min(rx + rw + M, WW)))
            ys, xs = np.mgrid[sw].astype(np.float64)
            X = np.stack([(xs - cx) * zmap[sw] / f_px, (ys - cy) * zmap[sw] / f_px, zmap[sw]], -1)
            bb = (slice(ry - sw[0].start, ry - sw[0].start + rh), slice(rx - sw[1].start, rx - sw[1].start + rw))
            tgt = RS.tm(B[ry:ry + rh, rx:rx + rw]).mean(-1).astype(np.float32)

            def seen(T):
                Mc = np.linalg.inv(Tc) @ T
                Xc = X @ Mc[:3, :3].T + Mc[:3, 3]
                return RS.warp(S, f_px * Xc[..., 0] / Xc[..., 2] + cx, f_px * Xc[..., 1] / Xc[..., 2] + cy)

            def score(d, K=10):
                if not (t_log[0] <= t0 + d and t0 + d + tau <= t_log[-1]):
                    return -1.0
                sim = np.mean([seen(T) for T in RD.poses(arm, t_log, q_log, np.linspace(t0 + d, t0 + d + tau, K), pupil)], 0)
                return grad_ncc(RS.tm(sim[bb]).mean(-1).astype(np.float32), tgt)

            ds = np.arange(-0.40, 0.4001, 0.01)
            sc = np.array([score(d) for d in ds])
            d1 = ds[int(np.argmax(sc))]
            fine = np.arange(d1 - 0.012, d1 + 0.0121, 0.002)
            fs = np.array([score(d, 16) for d in fine])
            best = float(fine[int(np.argmax(fs))])
            # blur length on the box for the calibrated and the best timing
            def blen(d):
                T2 = RD.poses(arm, t_log, q_log, [t0 + d, t0 + d + tau], pupil)
                D = RD.displacements(T2, zmap, f_px, cx, cy, (slice(ry, ry + rh), slice(rx, rx + rw)))
                return float(np.median(np.hypot(D[1][0] - D[0][0], D[1][1] - D[0][1])))
            b0 = blen(0.0)
            if b0 < a.min_px and blen(best) < a.min_px:
                continue
            ok = sc[int(np.argmin(np.abs(ds)))]
            half = ds[sc >= sc.max() - 0.5 * (sc.max() - np.median(sc))]
            row = dict(tag=rec["tag"], session=ses.name, shutter=rec["shutter"], tau=tau, delta_ms=1e3 * best, ncc_best=float(fs.max()), ncc_at_0=float(ok),
                       width_ms=1e3 * float(half.max() - half.min()), blur_cal_px=b0, blur_best_px=blen(best), scan_ms=(1e3 * ds).round(1).tolist(), scan=sc.round(4).tolist())
            rows.append(row)
            print(f"  {rec['tag']:22s} {rec['shutter']:>5s} s | best offset {row['delta_ms']:+6.0f} ms (NCC {row['ncc_best']:.3f}; {row['ncc_at_0']:.3f} at the calibrated lag; "
                  f"peak width {row['width_ms']:.0f} ms) | box blur {b0:5.1f} px calibrated, {row['blur_best_px']:5.1f} px at the best offset", flush=True)
    if not rows:
        print("no frame"); return 1
    by = {}
    for r in rows:
        by.setdefault(r["shutter"], []).append(r["delta_ms"])
    print("offset by shutter (ms): " + "; ".join(f"{k}: median {np.median(v):+.0f}, IQR [{np.percentile(v, 25):+.0f}, {np.percentile(v, 75):+.0f}], n {len(v)}"
                                                for k, v in sorted(by.items(), key=lambda kv: eval(kv[0]))))
    d = np.array([r["delta_ms"] for r in rows]); tau = np.array([r["tau"] for r in rows])
    A = np.c_[np.ones_like(tau), 1e3 * tau]
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    print(f"all {len(rows)} frames: median offset {np.median(d):+.0f} ms (IQR {np.percentile(d, 25):+.0f} to {np.percentile(d, 75):+.0f}); "
          f"linear fit delta = {coef[0]:+.0f} ms {coef[1]:+.3f} x exposure (ms)")
    json.dump(dict(rows=rows, fit_ms=[float(coef[0]), float(coef[1])], median_ms=float(np.median(d))), open(config.RES / "mb_real_sync.json", "w"), indent=1)
    mb_style.apply()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for r in rows:
        axs[0].plot(r["scan_ms"], r["scan"], lw=0.6, alpha=0.6)
    axs[0].axvline(0, color="k", lw=0.6, ls="--")
    axs[0].set_xlabel("offset from the calibrated lag (ms)", labelpad=1); axs[0].set_ylabel("gradient NCC", labelpad=1)
    axs[0].set_title("(a) photo vs rest frame moved along the log", fontsize=8, loc="left", pad=3)
    axs[1].semilogx(1e3 * tau, d, "o", ms=3, color=mb_style.OURS)
    tt = np.geomspace(1e3 * tau.min(), 1e3 * tau.max(), 20); axs[1].plot(tt, coef[0] + coef[1] * tt, "-", color=mb_style.MUTED, lw=0.9)
    axs[1].axhline(0, color="k", lw=0.6, ls="--")
    axs[1].set_xlabel("exposure (ms)", labelpad=1); axs[1].set_ylabel("best offset (ms)", labelpad=1)
    axs[1].set_title("(b) offset against exposure", fontsize=8, loc="left", pad=3)
    for ax in axs:
        ax.tick_params(length=2, pad=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(config.FIG / "mb_real_sync.pdf", dpi=300); plt.close(fig)
    print("wrote outputs/results/mb_real_sync.json, outputs/figures/mb_real_sync.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
