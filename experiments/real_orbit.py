"""Paper Fig. "orbit" (mb_real_orbit) and macros mb_orbit_numbers.tex. Why the real bokeh orbits draw rounded loops instead of crisp circles, hearts and stars: rebuild, from the joint log
of each orbit shot (robot/show_moves.py, data/real/captures/show/*/orbit_*.json), the path the camera actually
took during the exposure, and compare it with the commanded outline.

Model. Forward kinematics of the FR3 (MuJoCo Menagerie model; it reproduces the robot's own O_T_EE once the logged
62 mm flange-to-camera offset and the fixed 90 deg turn of the EE frame are applied). The orbit moves the camera frame
(the "sensor centre", 62 mm past the flange) on the outline while its axis passes through the pivot zf ahead. The
calibrated entrance pupil sits 93 mm further along the axis, so the pupil traces the outline scaled by (zf - 0.093)/zf.
The image of a distant light is its pinhole projection through the pupil at each logged instant inside the exposure
[t_request + lag, + tau]; that trace is the bokeh kernel the photo should show.

Per shot it reports: the share of one lap the exposure covers (closure), the timing offset between the exposure and the
path window the script aimed for, the geometric tracking error of the camera centre against the commanded outline
(outlines as in robot/show_moves.py), the speed ratio along the exposure
(brightness along the outline goes as 1/speed), the roll of the camera about its axis, and the kernel size in pixels.

    python experiments/real_orbit.py
Outputs: outputs/results/mb_real_orbit.json, outputs/numbers/mb_orbit_numbers.tex, outputs/figures/mb_real_orbit.pdf.
"""
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402

SHOW = config.CAPTURES / "show"
PUPIL = 0.093            # m past the camera frame (calibrated, paper Sec. 3.4)
LAG = 0.132              # s, shutter lag (calibrated)
F_FULL = 570.0 * 7952 / 1280   # px at full resolution, 16 mm
Z_LIGHT = 3.4            # m, fairy lights from the pupil (about 3 m behind the box)
SHOTS = [("circle", "20261130_160445/orbit_circle.json", True), ("heart", "20261130_160411/orbit_heart2.json", True),
         ("star", "20261130_160337/orbit_star.json", True), ("heart (2 s, first session)", "20261130_150927/orbit_heart.json", False)]

m = mujoco.MjModel.from_xml_path(str(config.FR3_XML)); d = mujoco.MjData(m)
SITE = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
RZ = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])      # menagerie flange -> Franka EE frame (checked against O_T_EE)


def cam_pose(q, F_T_CAM):
    d.qpos[:7] = q; mujoco.mj_kinematics(m, d)
    T = np.eye(4); T[:3, :3] = d.site_xmat[SITE].reshape(3, 3) @ RZ; T[:3, 3] = d.site_xpos[SITE]
    return T @ np.asarray(F_T_CAM)


def shape_pts(name, n):
    """Copy of shape_pts in robot/show_moves.py (the version that took these shots)."""
    a = np.linspace(0, 2 * np.pi, n)
    if name == "circle":
        return np.c_[np.cos(a), np.sin(a)]
    if name == "heart":
        x = 16 * np.sin(a) ** 3; y = -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))
        p = np.c_[x, y]; p -= p.mean(0); p /= np.max(np.linalg.norm(p, axis=1))
    elif name == "star":
        ang = np.pi / 2 + np.arange(11) * np.pi / 5; r = np.where(np.arange(11) % 2 == 0, 1.0, 0.42)
        p = np.c_[r * np.cos(ang), -r * np.sin(ang)]
    elif name == "heart2":
        b = np.linspace(0, np.pi + 0.6, 200)
        L = np.c_[-0.5 + 0.5 * np.cos(b), -0.35 - 0.5 * np.sin(b)]; R = np.c_[0.5 - 0.5 * np.cos(b), -0.35 - 0.5 * np.sin(b)]
        p = np.r_[L, [[0.0, 1.0]], R[::-1]]; p = np.r_[p, p[:1]]
    else:
        raise ValueError(name)
    if name != "heart":
        p = p - 0.5 * (p.max(0) + p.min(0)); p /= np.max(np.linalg.norm(p, axis=1))
    ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    g = np.linspace(0, ds[-1], n)
    return np.c_[np.interp(g, ds, p[:, 0]), np.interp(g, ds, p[:, 1])]


def analyse(path):
    rec = json.loads((SHOW / path).read_text()); ses = json.loads((SHOW / path).parent.joinpath("session.json").read_text())
    A = ses["args"]; FT = np.array(ses["F_T_CAM"]); zf, r = A["focus_m"], A["radius_mm"] / 1e3; tau = rec["tau"]
    t = np.array([x["t"] for x in rec["log"]]) - rec["t_move_start"]; Q = np.array([x["q"] for x in rec["log"]])
    Tc = cam_pose(ses["q_c"], FT)
    poses = [cam_pose(q, FT) for q in Q]
    # camera centre in the start pose's image plane (mm) and roll about the axis
    uv = np.array([(np.linalg.inv(Tc) @ P[:, 3])[:2] for P in poses]) * 1e3
    roll = np.array([np.degrees(np.arctan2(*(np.linalg.inv(Tc)[:3, :3] @ P[:3, 0])[[1, 0]])) for P in poses])
    # the light: on the start axis, Z_LIGHT past the start pupil
    Xl = Tc[:3, 3] + Tc[:3, 2] * (PUPIL + Z_LIGHT)
    def proj(P):
        c = P[:3, 3] + P[:3, 2] * PUPIL; x = P[:3, :3].T @ (Xl - c); return F_FULL * x[:2] / x[2]
    pix = np.array([proj(P) for P in poses])
    t_open = rec["t_request"] - rec["t_move_start"] + LAG
    win = rec["window_measured"]
    tt = np.linspace(t_open, t_open + tau, 400)
    pe = np.c_[np.interp(tt, t, pix[:, 0]), np.interp(tt, t, pix[:, 1])]
    ue = np.c_[np.interp(tt, t, uv[:, 0]), np.interp(tt, t, uv[:, 1])]
    # one lap = the camera centre's arc length over the aimed path window
    tw = np.linspace(win[0], win[1], 400); uw = np.c_[np.interp(tw, t, uv[:, 0]), np.interp(tw, t, uv[:, 1])]
    lap = np.sum(np.linalg.norm(np.diff(uw, axis=0), axis=1)); arc = np.sum(np.linalg.norm(np.diff(ue, axis=0), axis=1))
    k = (t >= t_open) & (t <= t_open + tau)                    # speed from the logged samples themselves (about 19 Hz),
    tk, uk = t[k], uv[k]                                        # over two-sample steps (some consecutive samples repeat)
    sp_log = np.linalg.norm(uk[2:] - uk[:-2], axis=1) / (tk[2:] - tk[:-2])
    out_rep = int(np.sum(np.all(np.diff(Q[k], axis=0) == 0, axis=1)))
    sp = np.interp(0.5 * (tt[1:] + tt[:-1]), tk[1:-1], sp_log)
    gap_px = float(np.linalg.norm(pe[-1] - pe[0]))
    out = dict(shape=A["shape"], zf=zf, radius_mm=r * 1e3, tau=tau, t_open=t_open, window=win, offset_ms=1e3 * (t_open - win[0]),
               lap_cover=float(arc / lap), gap_px=gap_px, speed_ratio=float(np.percentile(sp_log, 90) / max(np.percentile(sp_log, 10), 1e-9)), r_end_mm=float(np.linalg.norm(uv[-1])), repeated_samples=out_rep, speed_mean=float(np.mean(sp_log)),
               roll_range_deg=float(np.ptp(np.interp(tt, t, roll))), kernel_px=float(np.ptp(pe[:, 0])), kernel_py=float(np.ptp(pe[:, 1])),
               pupil_scale=(zf - PUPIL) / zf, log_hz=float(1 / np.median(np.diff(t))))
    cmd = None
    if True:                                                    # tracking against the commanded outline
        P = shape_pts(A["shape"], 2000) * r * 1e3
        # the commanded camera centre lies at (u, v) in the start pose's plane, exactly (look_pose keeps it there)
        dist = np.min(np.linalg.norm(ue[:, None, :] - P[None, :, :], axis=2), axis=1)
        out.update(track_rms_mm=float(np.sqrt(np.mean(dist ** 2))), track_max_mm=float(dist.max()))
        mean_r = float(np.mean(np.linalg.norm(ue, axis=1)))
        out.update(exec_mean_radius_mm=mean_r, cmd_mean_radius_mm=float(np.mean(np.linalg.norm(P, axis=1))))
        cmd = P
    return out, pe, ue, sp, cmd


def main() -> int:
    mb_style.apply()
    res, curves = [], []
    for name, path, in_fig in SHOTS:
        o, pe, ue, sp, cmd = analyse(path); o["name"] = name; o["in_figure"] = in_fig; res.append(o); curves.append((name, pe, ue, sp, cmd, o))
        print(f"{name:28s} zf {o['zf']:.2f} m r {o['radius_mm']:.0f} mm tau {o['tau']:.1f} s | offset {o['offset_ms']:+.0f} ms | lap covered {o['lap_cover']:.2f} "
              f"(ends {o['gap_px']:.0f} px apart) | speed max/min {o['speed_ratio']:.1f} | roll {o['roll_range_deg']:.2f} deg | kernel {o['kernel_px']:.0f}x{o['kernel_py']:.0f} px"
              + (f" | radius exec {o['exec_mean_radius_mm']:.1f} vs cmd {o['cmd_mean_radius_mm']:.1f} mm, at rest after {o['r_end_mm']:.1f}" + f" | tracking RMS {o['track_rms_mm']:.2f} mm, max {o['track_max_mm']:.2f} mm, mean radius {o['exec_mean_radius_mm']:.1f} mm" if "track_rms_mm" in o else ""))
    json.dump(res, open(config.RES / "mb_real_orbit.json", "w"), indent=1)

    # one row at column width: the camera-centre path of each shot (colour: speed) over the commanded outline
    fig, axs = plt.subplots(1, 4, figsize=(mb_style.COL_W, 1.22), gridspec_kw=dict(wspace=0.08))
    lim = max(max(np.abs(c[2]).max(), np.abs(c[4]).max() if c[4] is not None else 0) for c in curves) * 1.08
    for ax, (name, pe, ue, sp, cmd, o) in zip(axs, curves):
        if cmd is not None:
            ax.plot(cmd[:, 0], cmd[:, 1], color=mb_style.INK, lw=0.6, ls=(0, (2.5, 1.5)), label="commanded")
        sc = ax.scatter(ue[:-1, 0], ue[:-1, 1], c=sp, s=1.6, cmap="viridis", lw=0, vmin=0, vmax=60, label="executed")
        ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim); ax.grid(False)
        ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15])
        ax.set_title(name.replace(" (2 s, first session)", ", 2 s"), loc="center", pad=2)
        ax.set_xlabel("$u$ (mm)", labelpad=1)
        if ax is not axs[0]:
            ax.set_yticklabels([])
    axs[0].set_ylabel("$v$ (mm)", labelpad=1)
    cax = fig.add_axes([0.912, 0.30, 0.012, 0.48])
    cb = fig.colorbar(sc, cax=cax); cb.set_label("speed (mm/s)", labelpad=1.5); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, pad=1); cb.set_ticks([0, 30, 60])
    fig.subplots_adjust(left=0.115, right=0.9, bottom=0.27, top=0.86)
    fig.savefig(config.FIG / "mb_real_orbit.pdf")
    plt.close(fig)

    fg = [o for o in res if o["in_figure"]]
    c = next(o for o in res if o["shape"] == "circle")
    with open(config.NUM / "mb_orbit_numbers.tex", "w") as fh:
        fh.write("% generated by experiments/real_orbit.py -- do not edit\n")
        w = lambda k, v: fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")  # noqa: E731
        w("OrLapLo", f"{100 * min(o['lap_cover'] for o in fg):.0f}"); w("OrLapHi", f"{100 * max(o['lap_cover'] for o in fg):.0f}")
        w("OrOffLo", f"{min(o['offset_ms'] for o in fg):+.0f}"); w("OrOffHi", f"{max(o['offset_ms'] for o in fg):+.0f}")
        w("OrSpeedHi", f"{max(o['speed_ratio'] for o in fg):.1f}"); w("OrSpeedLo", f"{min(o['speed_ratio'] for o in fg):.1f}")
        w("OrRoll", f"{max(o['roll_range_deg'] for o in fg):.1f}")
        w("OrTrackRms", f"{c['track_rms_mm']:.1f}"); w("OrTrackMax", f"{c['track_max_mm']:.1f}"); w("OrExecR", f"{c['exec_mean_radius_mm']:.1f}")
        w("OrPupilScale", f"{c['pupil_scale']:.2f}"); w("OrPupilR", f"{c['radius_mm'] * c['pupil_scale']:.0f}")
        w("OrShrinkLo", f"{min(o['exec_mean_radius_mm'] / o['cmd_mean_radius_mm'] for o in fg):.2f}"); w("OrShrinkHi", f"{max(o['exec_mean_radius_mm'] / o['cmd_mean_radius_mm'] for o in fg):.2f}")
        w("OrEndR", f"{c['r_end_mm']:.1f}"); w("OrTrackRmsHi", f"{max(o['track_rms_mm'] for o in fg):.1f}"); w("OrTrackRmsLo", f"{min(o['track_rms_mm'] for o in fg):.1f}")
        w("OrGapLo", f"{min(o['gap_px'] for o in fg):.0f}"); w("OrGapHi", f"{max(o['gap_px'] for o in fg):.0f}")
        w("OrKerLo", f"{min(max(o['kernel_px'], o['kernel_py']) for o in fg):.0f}"); w("OrKerHi", f"{max(max(o['kernel_px'], o['kernel_py']) for o in fg):.0f}")
        w("OrRep", f"{np.mean([o['repeated_samples'] for o in fg]):.0f}")
        w("OrKernel", f"{np.mean([max(o['kernel_px'], o['kernel_py']) for o in fg]):.0f}"); w("OrLogHz", f"{c['log_hz']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
