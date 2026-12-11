"""Paper Fig. "Estimated against robot twist, per component" (mb_real_gt_scatter) and macros mb_gt_numbers.tex.

For every real frame in the working range (5-35 px predicted blur), plots each of the six twist components estimated from
the one photo (BlurTwist, robot stereo depth) against the robot's logged twist (xi = Ad^-1 J(q) qdot from the 100 Hz joint
log, averaged over the exposure window and moved to the entrance pupil; see blurtwist/real.py). Image as an IMU on the
same frames is drawn in grey. Each method uses its better global sign, chosen exactly as in experiments/real_stats.py.
Per-component slope (least squares through the origin) and R^2 are printed and written as macros.

    python experiments/real_gt_scatter.py
Input: mb_real_blur.json (experiments/real_benchmark.py), data/real/iaai.json.
Outputs: outputs/figures/mb_real_gt_scatter.pdf, outputs/numbers/mb_gt_numbers.tex
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402

LO, HI = 5, 35
LIM_V, LIM_W = 240.0, 32.0   # axis half-ranges: mm/s, deg/s


def better_sign(est, gt, vm, wm):
    """Flip est if -est is closer to gt in the speed-normalised metric used for the reported errors."""
    cost = lambda e: np.linalg.norm(e[:3] - gt[:3]) / vm + np.linalg.norm(e[3:] - gt[3:]) / wm  # noqa: E731
    return est if cost(est) <= cost(-est) else -est


def main() -> int:
    st = json.loads(config.result("mb_real_blur.json").read_text())
    vm, wm = st.get("v_mag", 0.15), st.get("w_mag", np.deg2rad(15))
    iap = config.IAAI_JSON
    ia = json.loads(iap.read_text()) if iap.exists() else {}
    rows = [r for r in st["rows"] if LO <= r["blur_px"] <= HI]
    G, E, I = [], [], []
    for r in rows:
        gt = np.array(r["gt"]); est = better_sign(np.array(r["full"]["est"]), gt, vm, wm)
        G.append(gt); E.append(est)
        o = ia.get(r.get("jpg", ""))
        I.append(better_sign(np.r_[o["v"], o["w"]], gt, vm, wm) if o else np.full(6, np.nan))
    G, E, I = map(np.array, (G, E, I))
    sc = np.r_[np.full(3, 1e3), np.full(3, np.rad2deg(1))]           # m/s -> mm/s, rad/s -> deg/s
    G, E, I = G * sc, E * sc, I * sc

    mb_style.apply()
    names = [r"$v_x$", r"$v_y$", r"$v_z$", r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
    units = ["mm/s"] * 3 + ["°/s"] * 3
    fig, axs = plt.subplots(2, 3, figsize=(3.4, 2.55))
    stats, n_clip = [], []
    for k, ax in enumerate(axs.flat):
        g, e, i = G[:, k], E[:, k], I[:, k]
        lim = LIM_V if k < 3 else LIM_W                                # one range per row; outliers pinned to the edge
        ax.plot([-lim, lim], [-lim, lim], color=mb_style.INK, lw=0.5, ls="--", zorder=1)
        ok = np.isfinite(i)
        ax.scatter(g[ok], np.clip(i[ok], -0.97 * lim, 0.97 * lim), s=5, marker="x", lw=0.5, color=mb_style.MUTED, zorder=2)
        inn = np.abs(e) <= lim
        ax.scatter(g[inn], e[inn], s=5, color=mb_style.OURS, lw=0, zorder=3)
        ax.scatter(g[~inn], np.clip(e[~inn], -0.97 * lim, 0.97 * lim), s=7, marker="^", facecolor="none", edgecolor=mb_style.OURS, lw=0.5, zorder=3)
        n_clip.append(int((~inn).sum()))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.tick_params(length=2, pad=1, labelsize=5.5)
        ax.set_title(f"{names[k]} ({units[k]})", fontsize=7, pad=2)
        mae = float(np.median(np.abs(e - g))); mae_i = float(np.nanmedian(np.abs(i - g)))
        slope = float(g @ e / (g @ g)); r2 = float(1 - np.sum((e - g) ** 2) / np.sum((g - g.mean()) ** 2))
        slope_i = float(g[ok] @ i[ok] / (g[ok] @ g[ok])) if ok.any() else np.nan
        stats.append((slope, r2, slope_i, mae, mae_i))
    fig.supxlabel("robot log", fontsize=7, y=0.01); fig.supylabel("from the photo", fontsize=7, x=0.01)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color=mb_style.OURS, label="ours"),
                        Line2D([], [], marker="x", ls="", ms=3, color=mb_style.MUTED, label="Image as an IMU")],
               loc="upper center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.02), handletextpad=0.2)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3, rect=(0.03, 0.03, 1, 0.94))
    fig.savefig(config.FIG / "mb_real_gt_scatter.pdf")
    plt.close(fig)

    r2 = np.array([s[1] for s in stats]); sl = np.array([s[0] for s in stats]); sli = np.array([s[2] for s in stats])
    print(f"n = {len(rows)} frames in {LO}-{HI} px")
    print(f"  points outside the axes (ours, per panel): {n_clip}")
    for n, (s, q, si, m, mi) in zip(["vx", "vy", "vz", "wx", "wy", "wz"], stats):
        print(f"  {n}: slope ours {s:.2f}, R^2 ours {q:.3f}, median |err| ours {m:.2f} | Image-as-IMU slope {si:.2f}, median |err| {mi:.2f}")
    with open(config.NUM / "mb_gt_numbers.tex", "w") as fh:
        fh.write("% generated by experiments/real_gt_scatter.py -- do not edit\n")
        fh.write(f"\\newcommand{{\\GtN}}{{{len(rows)}}}\n")
        fh.write(f"\\newcommand{{\\GtRtwoRotMin}}{{{r2[3:].min():.2f}}}\n\\newcommand{{\\GtRtwoTraMin}}{{{r2[:3].min():.2f}}}\n")
        fh.write(f"\\newcommand{{\\GtSlopeMin}}{{{sl.min():.2f}}}\n\\newcommand{{\\GtSlopeMax}}{{{sl.max():.2f}}}\n")
        fh.write(f"\\newcommand{{\\GtSlopeIaRot}}{{{np.nanmean(sli[3:]):.2f}}}\n")
        fh.write(f"\\newcommand{{\\GtSlopeRotMin}}{{{sl[3:].min():.2f}}}\n\\newcommand{{\\GtSlopeRotMax}}{{{sl[3:].max():.2f}}}\n")
        fh.write(f"\\newcommand{{\\GtRtwoRotMax}}{{{r2[3:].max():.2f}}}\n")
        me = np.array([q[3] for q in stats]); mi = np.array([q[4] for q in stats])
        fh.write(f"\\newcommand{{\\GtMaeVMax}}{{{me[:3].max():.0f}}}\n\\newcommand{{\\GtMaeWMax}}{{{me[3:].max():.1f}}}\n")
        fh.write(f"\\newcommand{{\\GtMaeIaVMin}}{{{mi[:3].min():.0f}}}\n\\newcommand{{\\GtMaeIaWMin}}{{{mi[3:].min():.1f}}}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
