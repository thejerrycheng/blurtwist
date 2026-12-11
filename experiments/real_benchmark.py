"""Real-robot benchmark (paper Sec. 5, Table "bench" (a), Figs. "real twist" and "GT scatter"): the 6-DoF camera
twist from each motion-blurred photo of a capture session, against the twist the robot's joint log says the camera had
during that exposure.

Input: a session folder written by robot/blur_capture.py (data/real/captures/blur/<session>/: one JSON per trial with
the robot log and the photo's name) and the photos (data/real/captures/<day>/*.jpg). Same estimator as the simulated
study (blurtwist/twist.py), with the real camera model and ground truth of blurtwist/real.py. Depth: the robot's stereo
depth map (default) or, with --plane, one fronto-parallel plane at the calibrated distance.

Because the exposure timing may be off, each trial also reports the direction error (degrees between the estimated and
true twist directions, each part scaled by its nominal speed), which a timing error does not change on a screw path.

    python experiments/real_benchmark.py all_motion                                  # -> mb_real_blur (the benchmark)
    python experiments/real_benchmark.py all_motion --plane --name mb_real_blur_plane
    python experiments/real_benchmark.py 20261130_151206 --name mb_real_blur_aperture  # aperture ladder
    python experiments/real_benchmark.py 20261130_150219 --name mb_real_blur_long      # long exposures
    python experiments/real_benchmark.py all_motion --limit 12 --name quick_benchmark  # smoke test

Outputs: outputs/results/<name>.json, outputs/figures/<name>.pdf; for the default name also
outputs/numbers/mb_real_blur_numbers.tex. About 1 s per photo.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402
from blurtwist import twist as P  # noqa: E402
from blurtwist.real import LO, HI, MODELS, SENSOR_MM, WW, direction_err, estimate, load_linear, log_twist, set_camera  # noqa: E402
from blurtwist.kinematics import Arm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session name under data/real/captures/blur, or a session folder")
    ap.add_argument("--captures", default=str(config.CAPTURES), help="folder holding <day>/<photo>")
    ap.add_argument("--calib", default=str(config.CALIB), help="calibration from robot/blur_calib.py")
    ap.add_argument("--depth", default=str(config.DEPTH), help="per-pixel depth map (.npy, H x 1280, metres; experiments/real_depth_pair.py)")
    ap.add_argument("--plane", action="store_true", help="one fronto-parallel plane at the calibrated distance instead of the depth map")
    ap.add_argument("--z", type=float, default=None, help="plane distance in m (default: calibration, else 0.55)")
    ap.add_argument("--focal-mm", type=float, default=None, help="lens focal length (default: calibration, photo metadata, else 35)")
    ap.add_argument("--pupil-mm", type=float, default=None, help="entrance pupil ahead of the modelled camera origin (default: calibration, else 0)")
    ap.add_argument("--name", default="mb_real_blur", help="output name; a non-default name leaves the paper's macros alone")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N trials (smoke test)")
    a = ap.parse_args()

    name = a.name
    ses = Path(a.session) if Path(a.session).is_dir() else config.CAPTURES / "blur" / a.session
    ses = ses.resolve()
    caps = Path(a.captures).resolve()
    cal = json.loads(Path(a.calib).read_text()) if a.calib and Path(a.calib).exists() else {}
    z = a.z or cal.get("z_m") or 0.55
    zmap = None if a.plane else np.load(a.depth).astype(float)
    if zmap is not None:
        z = float(np.median(zmap))                       # the plane value is still used for the nominal blur length
    pupil = 1e-3 * a.pupil_mm if a.pupil_mm is not None else cal.get("pupil_z_m", 0.0)
    meta = json.loads((ses / "session.json").read_text())
    arm = Arm()
    arm.F_T_EE = np.array(meta["F_T_CAM"])
    print(f"session {ses.name}: " + ("depth map, median" if zmap is not None else "plane") + f" Z = {z:.3f} m ({'calibrated' if cal.get('z_m') and not a.z else 'given/assumed'}), "
          f"lead {'%.3f s (calibrated)' % cal['lead_s'] if cal.get('lead_s') is not None else 'per trial (uncalibrated guess)'}, pupil offset {1e3 * pupil:.0f} mm")

    rows, show = [], None
    trials = sorted(ses.glob("*_r*.json"))[:a.limit]
    for f in trials:
        rec = json.loads(f.read_text())
        ph = rec.get("photo")
        jpg = ph and next((x for x in ph["files"] if x.lower().endswith((".jpg", ".jpeg"))), None)
        if not jpg:
            print(f"  {rec['tag']:22s} no JPEG; skipped"); continue
        pm = caps / ph["day"] / (Path(jpg).stem + ".json")
        pmeta = json.loads(pm.read_text()) if pm.exists() and pm != f else {}
        f_mm = a.focal_mm or cal.get("focal_mm") or pmeta.get("focal_mm") or 35.0
        img = load_linear(caps / ph["day"] / jpg)
        set_camera(img.shape[0], f_mm / SENSOR_MM * WW)
        tau = rec["tau"]
        lead = cal["lead_s"] if cal.get("lead_s") is not None else rec.get("lead_s", 0.35)
        gt, hz = log_twist(arm, rec, rec["t_fire"] + lead, tau, pupil) if rec.get("t_fire") else (None, 0.0)
        if gt is None:
            print(f"  {rec['tag']:22s} the robot log does not cover the exposure; skipped"); continue
        r = estimate(img, tau, z if zmap is None else zmap)
        # nominal blur length: median over three image points of the true twist's blur at the plane distance
        blur = tau * np.linalg.norm(P.jac(np.array([0.0, 300, -300]), np.array([0.0, 150, -150]), np.full(3, z)) @ gt, axis=1)
        row = dict(tag=rec["tag"], jpg=jpg, twist=rec["twist"], shutter=rec["shutter"], tau=tau, f_mm=f_mm, n_patch=r["n_patch"], blur_px=float(np.median(blur)),
                   gt=gt.tolist(), log_hz=hz, lead_s=lead)
        for m_ in MODELS:
            est = r[m_]["est"]
            ev, ew = P.errs(est, gt)
            row[m_] = dict(ev=ev, ew=ew, dir_deg=direction_err(est, gt) if m_ == "full" else direction_err(np.r_[0, 0, 0, est[3:]], np.r_[0, 0, 0, gt[3:]]),
                           n_in=int(r[m_]["inl"].sum()), est=est.tolist())
        rows.append(row)
        if show is None or (row["twist"] == "pan" and row["shutter"] == "1/30"):
            show = dict(img=img, obs=r["obs"], inl=r["full"]["inl"], gt=gt, tau=tau, tag=rec["tag"], z=z, f=P.F, h=img.shape[0])
        print(f"  {rec['tag']:22s} blur {row['blur_px']:5.1f} px  patches {row['n_patch']:3d} (in {row['full']['n_in']:3d})"
              f" | true |w| {np.rad2deg(np.linalg.norm(gt[3:])):5.1f} deg/s |v| {1e3 * np.linalg.norm(gt[:3]):5.0f} mm/s"
              f" | 6-DoF dw {row['full']['ew']:5.2f} deg/s dv {row['full']['ev']:6.1f} mm/s dir {row['full']['dir_deg']:5.1f} deg | rot-only dw {row['rot']['ew']:5.2f}", flush=True)
    if not rows:
        print("no usable trial"); return 1

    allrows = rows
    inr = [q for q in rows if LO <= q["blur_px"] <= HI]                 # the estimator's working range of blur length
    for label, rows in [("all frames", allrows), (f"blur {LO}-{HI} px", inr or allrows)]:
        med = lambda k, m_="full": float(np.median([q[m_][k] for q in rows]))  # noqa: E731
        iqr = lambda k: np.percentile([q["full"][k] for q in rows], [25, 75]).round(2).tolist()  # noqa: E731
        print(f"{label:14s} n {len(rows):3d} | 6-DoF: dw median {med('ew'):.2f} deg/s (IQR {iqr('ew')}), dv median {med('ev'):.1f} mm/s (IQR {iqr('ev')}), "
              f"direction {med('dir_deg'):.1f} deg | rotation only: dw median {med('ew', 'rot'):.2f} deg/s")
    pure = [q for q in rows if q["twist"] in ("pan", "tilt", "roll")]
    if pure:
        print(f"pure rotations in range, rotation-only fit: dw median {np.median([q['rot']['ew'] for q in pure]):.2f} deg/s (n {len(pure)})")
    n_in, S_IN = len(rows), dict(ew=med("ew"), ev=med("ev"), dir_deg=med("dir_deg"), ew_rot=med("ew", "rot"))
    rows = allrows
    json.dump(dict(session=ses.name, blur_range_px=[LO, HI], n_in_range=n_in, summary_in_range=S_IN, focal_mm=rows[0]["f_mm"], synthetic=False, z_m=z, pupil_z_m=pupil, calibrated_lead=cal.get("lead_s"), rows=rows,
                   v_mag=P.V_MAG, w_mag=P.W_MAG), open(config.RES / f"{name}.json", "w"), indent=1)

    # figure: one photo with its blur vectors, and estimated against logged speeds
    mb_style.apply()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    set_camera(show["h"], show["f"])
    a0 = axs[0]; a0.imshow(P.tonemap(show["img"], 1.0)); a0.grid(False)
    o = show["obs"]
    pr = show["tau"] * P.jac(o[:, 0], o[:, 1], o[:, 4]) @ show["gt"] if len(o) else np.zeros((0, 2))
    for i in range(len(o)):
        c = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY])
        a0.plot(*np.c_[c - pr[i] / 2, c + pr[i] / 2], color="w", lw=2.0, solid_capstyle="round", alpha=0.9)
        a0.plot(*np.c_[c - o[i, 2:4] / 2, c + o[i, 2:4] / 2], color=mb_style.OURS if show["inl"][i] else "#D03030", lw=0.9, solid_capstyle="round")
    a0.set_xlim(0, WW); a0.set_ylim(show["h"], 0); a0.axis("off")
    a0.set_title(f"(a) {show['tag'].replace('_', ' ')}: measured blur (colour) on the robot's (white)", fontsize=7.5, loc="left", pad=3)
    for ax_, part, unit, sc in [(axs[1], slice(3, 6), "deg/s", np.rad2deg(1)), (axs[2], slice(0, 3), "mm/s", 1e3)]:
        tr = np.array([np.linalg.norm(np.array(q["gt"])[part]) for q in rows]) * sc
        es = np.array([np.linalg.norm(np.array(q["full"]["est"])[part]) for q in rows]) * sc
        hi_ = 1.15 * max(tr.max(), es.max(), 1e-6)
        ax_.plot([0, hi_], [0, hi_], "--", color=mb_style.INK, lw=0.8, label="ideal")
        ax_.plot(tr, es, "o", color=mb_style.OURS, ms=3.5, label="6-DoF, " + ("stereo depth" if zmap is not None else "plane depth"))
        if part.start == 3:
            er = np.array([np.linalg.norm(np.array(q["rot"]["est"])[part]) for q in rows]) * sc
            ax_.plot(tr, er, "s", color=mb_style.MUTED, ms=3, mfc="none", label="rotation only")
        ax_.set_xlim(0, hi_); ax_.set_ylim(0, hi_)
        ax_.set_xlabel(f"robot log ({unit})", labelpad=1); ax_.set_ylabel(f"from the blur ({unit})", labelpad=1)
        ax_.set_title(("(b) angular speed" if part.start == 3 else "(c) linear speed"), fontsize=8, loc="left", pad=3)
        ax_.tick_params(length=2, pad=1.5); ax_.legend(fontsize=6.5, loc="upper left", borderpad=0.1, labelspacing=0.2, handlelength=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(config.FIG / f"{name}.pdf", dpi=300); plt.close(fig)
    print("wrote", config.RES / f"{name}.json", config.FIG / f"{name}.pdf")
    if name == "mb_real_blur":
        config.write_macros(config.NUM / "mb_real_blur_numbers.tex",
                            {"RbN": len(rows), "RbNin": n_in, "RbEw": f"{S_IN['ew']:.2f}", "RbEv": f"{S_IN['ev']:.0f}", "RbDir": f"{S_IN['dir_deg']:.1f}",
                             "RbEwRot": f"{S_IN['ew_rot']:.2f}", "RbZ": f"{z:.2f}", "RbLeadMs": f"{1e3 * (cal.get('lead_s') or 0):.0f}"},
                            "experiments/real_benchmark.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
