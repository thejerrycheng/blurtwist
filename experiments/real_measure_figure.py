"""Paper Fig. "What the robot measures" (mb_measure): the robot's depth and the exposure timing check.

(a) sharp photo at the centre pose, (b) trusted depth from the 40 mm truck pair (experiments/real_depth_pair.py),
(c) gradient-NCC scans of each blurred photo against the rest frame moved along the logged path,
(d) best offset per photo against exposure (experiments/real_sync.py, mb_real_sync.json).
A photo counts as matched when its best offset lies inside the +-60 ms window the deblurring test searches
(experiments/real_deblur.py); the others are drawn as grey crosses and left out of that test.

    python experiments/real_measure_figure.py
Output: outputs/figures/mb_measure.pdf.
"""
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

WIN_MS = 60.0


def label(ax, t):
    ax.set_title(t, loc="left", pad=2.5)


def main() -> int:
    cal = json.loads(config.CALIB.read_text())
    g0 = cv2.imread(str(config.CAPTURES / cal["centre_jpg"]), cv2.IMREAD_COLOR)[..., ::-1]   # the centre photo, in colour
    zt = np.load(config.result("depth_pair_trusted.npy"))
    info = json.loads(config.result("depth_pair.json").read_text())
    rows = json.loads(config.result("mb_real_sync.json").read_text())["rows"]
    mb_style.apply()

    W = mb_style.COL_W
    h_img = (W - 0.06) / 2 * g0.shape[0] / g0.shape[1]
    fig = plt.figure(figsize=(W, h_img + 2.22))
    H = fig.get_figheight()
    fx, fy = (lambda v: v / W), (lambda v: v / H)
    top = H - 0.20
    iw = (W - 0.06) / 2
    a1 = fig.add_axes([0, fy(top - h_img), fx(iw), fy(h_img)])
    a2 = fig.add_axes([fx(iw + 0.06), fy(top - h_img), fx(iw), fy(h_img)])
    cax = fig.add_axes([fx(iw + 0.06 + 0.12 * iw), fy(top - h_img - 0.13), fx(0.76 * iw), fy(0.045)])   # thin horizontal bar under (b)
    a1.imshow(g0); label(a1, "(a) Scene at rest")
    q = info["z_percentiles_m"]
    im = a2.imshow(zt, cmap=mb_style.DEPTH_CMAP, vmin=0.9 * q[0], vmax=1.1 * q[-1]); label(a2, "(b) Depth, 40 mm pair")
    for ax in (a1, a2):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(mb_style.GRID); sp.set_linewidth(0.5)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(length=1.5, pad=1)
    cb.set_ticks([0.5, 1, 2, 3]); cb.ax.set_xticklabels(["0.5", "1", "2", "3 m"])

    ph = 1.30
    b3 = fig.add_axes([fx(0.36), fy(0.33), fx(1.20), fy(ph)])
    b4 = fig.add_axes([fx(2.02), fy(0.33), fx(1.22), fy(ph)])
    for r in rows:
        x, y = np.asarray(r["scan_ms"]), np.asarray(r["scan"])
        k = (np.abs(x) <= 300) & (y > -0.5)
        ok = abs(r["delta_ms"]) < WIN_MS
        b3.plot(x[k], y[k], lw=0.7, color=mb_style.OURS if ok else mb_style.MUTED, alpha=0.55 if ok else 0.8)
    b3.axvline(0, color=mb_style.INK, lw=0.6, ls="--")
    b3.set_xlim(-300, 300); b3.set_xticks([-300, 0, 300])
    b3.set_xlabel("time offset (ms)", labelpad=1); b3.set_ylabel("gradient NCC", labelpad=1)
    label(b3, "(c) Match vs. offset")

    tau = np.array([r["tau"] for r in rows]); d = np.array([r["delta_ms"] for r in rows])
    ok = np.abs(d) < WIN_MS
    b4.axhspan(-20, 20, color=mb_style.OURS, alpha=0.12, lw=0)
    b4.axhline(0, color=mb_style.INK, lw=0.6, ls="--")
    b4.semilogx(tau[ok], d[ok], "o", ms=3.2, color=mb_style.OURS, label=f"matched ({ok.sum()})")
    b4.semilogx(tau[~ok], d[~ok], "x", ms=4, mew=1.0, color=mb_style.MUTED, label=f"unresolved ({(~ok).sum()})")
    b4.set_xticks([1 / 15, 1 / 8, 1 / 4, 1 / 2]); b4.set_xticklabels(["1/15", "1/8", "1/4", "1/2"]); b4.minorticks_off()
    b4.set_xlim(1 / 15 / 1.35, 1 / 2 * 1.35)
    b4.set_xlabel("exposure (s)", labelpad=1); b4.set_ylabel("best offset (ms)", labelpad=1)
    b4.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)
    label(b4, "(d) Best offset")
    for ax in (b3, b4):
        ax.tick_params(length=2, pad=1.5)

    fig.savefig(config.FIG / "mb_measure.pdf", dpi=300)
    plt.close(fig)
    print(f"matched {ok.sum()}/{len(ok)} (|offset| < {WIN_MS:.0f} ms); within 30 ms: {(np.abs(d) <= 30).sum()}; "
          f"matched median {np.median(d[ok]):+.0f} ms, IQR {np.percentile(d[ok], 25):+.0f} to {np.percentile(d[ok], 75):+.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
