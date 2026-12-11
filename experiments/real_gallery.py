"""Paper Fig. "real gallery" (mb_real_gallery): real frames across camera motions: for each motion, the blurred photo with the measured blur vectors over the
blur the robot's twist predicts, and the six twist components from the robot log, from BlurTwist and from Image as an IMU
(after the better global sign for each method).

    python experiments/real_gallery.py
Inputs: mb_real_blur.json (experiments/real_benchmark.py, all_motion session), data/real/iaai.json,
data/real/depth_pair.npy, data/real/captures.
Output: outputs/figures/mb_real_gallery.pdf.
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
from blurtwist import twist as P  # noqa: E402
from blurtwist import real as RB  # noqa: E402

PICK = [("pan", "pan right"), ("r_pan", "pan left"), ("tilt", "tilt"), ("roll", "roll"), ("truck", "truck"), ("r_dolly", "dolly out"),
        ("pedestal", "pedestal"), ("mix2", "mixed move"), ("mix5", "mixed move"), ("pan_x2", "pan, 2x speed")]


def main():
    caps = config.CAPTURES; cal = json.loads(config.CALIB.read_text())
    st = json.load(open(config.result("mb_real_blur.json"))); ia = json.load(open(config.IAAI_JSON))
    Z = np.load(config.DEPTH).astype(float)
    chosen = []
    for tw, label in PICK:
        c = [r for r in st["rows"] if (r["tag"].rsplit("_", 2)[0] == tw) and 10 <= r["blur_px"] <= 30 and r.get("jpg") in ia]
        if not c:
            continue
        r = min(c, key=lambda r: abs(r["blur_px"] - 18))
        chosen.append((r, label))
    mb_style.apply()
    n = len(chosen); nc = 3; nr = (n + nc - 1) // nc
    fig, axs = plt.subplots(nr, 2 * nc, figsize=(7.0, 1.18 * nr + 0.32), gridspec_kw=dict(width_ratios=[1.35, 1] * nc, wspace=0.10, hspace=0.38))
    names = ["$v_x$", "$v_y$", "$v_z$", r"$\omega_x$", r"$\omega_y$", r"$\omega_z$"]
    sc = np.r_[np.ones(3) * 1e3 / 150, np.ones(3) * np.rad2deg(1) / 15]
    for ax in axs.ravel(): ax.axis("off")
    for i, (r, label) in enumerate(chosen):
        ax, ax2 = axs[i // nc, 2 * (i % nc)], axs[i // nc, 2 * (i % nc) + 1]
        img = RB.load_linear(caps / "20261130" / r["jpg"]); h = img.shape[0]
        RB.set_camera(h, cal["focal_mm"] / RB.SENSOR_MM * RB.WW)
        e = RB.estimate(img, r["tau"], Z)
        o, inl, gt = e["obs"], e["full"]["inl"], np.array(r["gt"])
        ax.imshow(np.clip(img, 0, 1) ** (1 / 2.2))
        pr = r["tau"] * P.jac(o[:, 0], o[:, 1], o[:, 4]) @ gt
        for k in range(len(o)):
            if not inl[k]: continue
            c_ = np.array([o[k, 0] + P.CX, o[k, 1] + P.CY])
            ax.plot(*np.c_[c_ - pr[k] / 2, c_ + pr[k] / 2], color="w", lw=1.1, solid_capstyle="round", alpha=0.9)
            ax.plot(*np.c_[c_ - o[k, 2:4] / 2, c_ + o[k, 2:4] / 2], color=mb_style.OURS, lw=0.6, solid_capstyle="round")
        ax.set_title(f"({chr(97 + i)}) {label}, {r['shutter']} s", fontsize=8, loc="left", pad=2)
        ours = np.array(r["full"]["est"]); q = ia[r["jpg"]]; iaai = np.r_[q["v"], q["w"]]
        flip = lambda est: est if np.linalg.norm((est - gt) * sc) <= np.linalg.norm((-est - gt) * sc) else -est  # noqa: E731
        ours, iaai = flip(ours), flip(iaai)
        ax2.axis("on"); x = np.arange(6); wdt = 0.27
        bk = dict(lw=0.8)                                      # bars: light fill, saturated same-hue edge
        ax2.bar(x - wdt, gt * sc, wdt, color=mb_style.MUTED_FILL, edgecolor=mb_style.MUTED, **bk)
        ax2.bar(x, ours * sc, wdt, color=mb_style.OURS_FILL, edgecolor=mb_style.OURS, **bk)
        ax2.bar(x + wdt, iaai * sc, wdt, color=mb_style.BASE_FILL, edgecolor=mb_style.BASE, **bk)
        ew_i = np.rad2deg(np.linalg.norm(iaai[3:] - gt[3:]))
        ax2.set_title(f"{r['full']['ew']:.1f} vs {ew_i:.1f}°/s", fontsize=7, fontweight="normal", loc="left", pad=2)
        ax2.axhline(0, color=mb_style.GRIDTEXT, lw=0.4); lim = max(1.25, 1.15 * np.abs(gt * sc).max()); ax2.set_ylim(-lim, lim)
        ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=7); ax2.tick_params(length=1.5, pad=0.5, labelsize=7)
        for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=mb_style.MUTED_FILL, edgecolor=mb_style.MUTED, lw=0.8), Patch(facecolor=mb_style.OURS_FILL, edgecolor=mb_style.OURS, lw=0.8), Patch(facecolor=mb_style.BASE_FILL, edgecolor=mb_style.BASE, lw=0.8)], ["robot log", "ours", "Image as an IMU"],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.09)
    fig.savefig(config.FIG / "mb_real_gallery.pdf", dpi=220)
    plt.close(fig)
    print("wrote outputs/figures/mb_real_gallery.pdf:", [f"{r['tag']} ({lab})" for r, lab in chosen])


if __name__ == "__main__":
    main()
