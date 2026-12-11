"""What the aperture does to reading motion from blur, in simulation (paper Sec. 4 "aperture", macros
mb_aperture_numbers.tex).

A real lens adds defocus to motion blur. Each frame is the mean of n renders, every one at its own instant of the
exposure (camera pose T0 exp(xi t)) AND its own point of the lens aperture (off-axis pinhole with the principal point
shifted so the focus plane z_f stays registered: a thin-lens model). n grows with the
area of the largest defocus disc, so bokeh is sampled without ghost copies. Lens: 50 mm, focused on the white king.
The sensor exposure is held constant across f-numbers (as with ISO or ND compensation), so only the optics change.

Outputs: outputs/figures/mb_aperture.pdf, outputs/numbers/mb_aperture_numbers.tex, outputs/results/mb_aperture.json,
outputs/assets/aperture/ap_f*.jpg. Seeded. Usage: python experiments/sim_aperture.py   (about 20 min)
"""
import json
import sys
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, sim, style as mb_style  # noqa: E402
from blurtwist import scene as S  # noqa: E402
from blurtwist import twist as P  # noqa: E402

OUT, PA = config.FIG, config.ASSETS / "aperture"
PA.mkdir(parents=True, exist_ok=True)
FNUM = [1.4, 2.8, 5.6, 11.0, 22.0]
FOCAL_M = 0.050
TAU = 1 / 30
N_TW = 6
m, d = sim.m, sim.d
CAM = sim.CAM
ZF = float(sim.info["z_king"])
mb_style.apply()


def disk(n, rng):
    """n well-spread points in the unit disk (golden-angle spiral, randomly rotated)."""
    k = np.arange(n) + 0.5
    r, th = np.sqrt(k / n), k * np.pi * (3 - np.sqrt(5)) + rng.uniform(0, 2 * np.pi)
    return np.c_[r * np.cos(th), r * np.sin(th)]


def frame(r, xi, N, n, rng):
    """Blurred, defocused frame: n renders over (time in the exposure) x (point on the aperture of diameter f/N)."""
    A = 0.0 if N is None else FOCAL_M / N
    ts = (rng.permutation(n) + rng.uniform(0, 1, n)) / n * TAU - TAU / 2        # stratified in time, decorrelated from the lens
    uv = disk(n, rng) * A / 2
    acc = 0
    for t, (u, v) in zip(ts, uv):
        R, p = P.exp_twist(xi, t)
        Rw = sim.R0 @ R
        m.cam_pos[CAM] = S.LENS + sim.R0 @ (p + R @ np.array([u, -v, 0.0]))           # camera frame: x right, y down
        q = Rotation.from_matrix(np.c_[Rw[:, 0], -Rw[:, 1], -Rw[:, 2]]).as_quat()
        m.cam_quat[CAM] = [q[3], q[0], q[1], q[2]]
        m.cam_intrinsic[CAM, 2:4] = [-S.F_LEN * u / ZF, -S.F_LEN * v / ZF]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=CAM, scene_option=sim.OPT)
        acc = acc + (r.render() / 255.0) ** 2.2
    m.cam_intrinsic[CAM, 2:4] = 0
    x = acc / n
    return (rng.poisson(np.clip(x, 0, None) * P.PHOTONS) + rng.normal(0, P.READ, x.shape)) / P.PHOTONS


def main():
    rng = np.random.default_rng(P.SEED + 21)
    r = mujoco.Renderer(m, P.H, P.W)
    rd = mujoco.Renderer(m, P.H, P.W); rd.enable_depth_rendering()
    Z = sim.depth_map(rd)
    WT = P.texture_weight(sim.sharp(r, np.zeros(6), 0.0))
    u = lambda a: a / np.linalg.norm(a)
    g = np.random.default_rng(P.SEED)
    TW = [np.r_[P.V_MAG * u(g.normal(size=3)), P.W_MAG * u(g.normal(size=3))] for _ in range(P.N_TWIST)][:N_TW]
    yy, xx = np.mgrid[:P.H, :P.W]
    Jall = P.jac((xx - P.CX).ravel()[::97], (yy - P.CY).ravel()[::97], Z.ravel()[::97])
    zs = np.percentile(Z, [1, 99])
    replot = "plot" in sys.argv                        # `sim_aperture.py plot`: redraw the figure from the last local run (saves ~20 min)
    rows, shots = (json.load(open(config.RES / "mb_aperture.json"))["rows"], {}) if replot else ([], {})
    for N in ([] if replot else FNUM + [None]):
        A = 0.0 if N is None else FOCAL_M / N
        coc = P.F * A * np.max(np.abs(1 / zs - 1 / ZF))                       # largest defocus disc (px)
        for k, xi in enumerate(TW):
            blur = TAU * np.linalg.norm(Jall @ xi, axis=1)
            n = int(np.clip(1.3 * coc ** 2 + 4 * np.percentile(blur, 99), 60, 3000))
            B = frame(r, xi, N, n, rng)
            obs = P.local_blurs(B, Z, wt=WT)
            est, inl = P.solve_twist(obs, TAU, list(range(6)), np.random.default_rng(P.SEED + 1)) if len(obs) else (np.zeros(6), np.zeros(0, bool))
            ev, ew = P.errs(est, xi)
            rows.append(dict(N=N, twist=k, coc=float(coc), n=n, blur=float(np.median(blur)), n_patch=len(obs), n_in=int(inl.sum()), ev=ev, ew=ew))
            print(f"f/{N if N else 'pinhole':>7}  twist {k}  defocus disc <= {coc:5.1f} px  renders {n:4d}  patches {len(obs):3d} in {int(inl.sum()):3d}"
                  f"  dw {ew:6.2f} deg/s  dv {ev:7.1f} mm/s", flush=True)
            if k == 0:
                shots[N] = B
                Image.fromarray((np.clip(P.tonemap(B), 0, 1) * 255).astype(np.uint8)).save(PA / f"ap_f{'inf' if N is None else str(N).replace('.', 'p')}.jpg", quality=92)
    json.dump(dict(rows=rows, focal_m=FOCAL_M, zf=ZF, tau=TAU, fnum=FNUM), open(config.RES / "mb_aperture.json", "w"), indent=1)

    med = lambda N, key: float(np.median([q[key] for q in rows if q["N"] == N]))
    print("\nf-number  defocus disc[px]  patches  inliers  dw median [deg/s]  dv median [mm/s]")
    for N in FNUM + [None]:
        print(f"{'pinhole' if N is None else f'f/{N:g}':>8}  {med(N, 'coc'):8.1f}  {med(N, 'n_patch'):7.0f}  {med(N, 'n_in'):7.0f}  {med(N, 'ew'):9.2f}  {med(N, 'ev'):9.1f}")

    # figure: the same frame at each aperture, and error against f-number
    fig = plt.figure(figsize=(7.0, 1.55))
    show = [1.4, 2.8, 5.6, 22.0]
    gs = fig.add_gridspec(1, len(show) + 1, width_ratios=[1] * len(show) + [1.35], wspace=0.06, left=0.004, right=0.995, top=0.86, bottom=0.22)
    for i, N in enumerate(show):
        a = fig.add_subplot(gs[i]); a.imshow(np.asarray(Image.open(PA / f"ap_f{str(N).replace('.', 'p')}.jpg"))[20:320, 430:830] if replot else P.tonemap(shots[N][20:320, 430:830]), interpolation="nearest"); a.axis("off")
        a.set_title(f"({'abcd'[i]}) f/{N:g}", fontsize=8, loc="left", pad=2)
    a = fig.add_subplot(gs[-1])
    xs = np.arange(len(FNUM) + 1)
    for key, lab in [("ew", "angular (deg/s)")]:
        q = np.array([np.percentile([w[key] for w in rows if w["N"] == N], [25, 50, 75]) for N in FNUM + [None]])
        a.fill_between(xs, q[:, 0], q[:, 2], color=mb_style.OURS, alpha=0.22, lw=0); a.plot(xs, q[:, 1], color=mb_style.OURS, marker="o", lw=1.4, label=lab)
    a.axhline(np.rad2deg(P.W_MAG), color="#1A1A1D", lw=0.8, ls="--")
    a.set_yscale("log"); a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g")); a.set_xticks(xs); a.set_xticklabels([f"{N:g}" for N in FNUM] + ["pin"], fontsize=7)
    a.set_xlabel("f-number", labelpad=1); a.set_ylabel("angular error (deg/s)" + mb_style.DOWN, labelpad=1); a.tick_params(length=2, pad=1.5)
    pos = a.get_position(); a.set_position([pos.x0 + 0.06, pos.y0, pos.width - 0.06, pos.height])
    fig.savefig(OUT / "mb_aperture.pdf", dpi=300)

    ok = [N for N in FNUM if med(N, "ew") < 0.2 * np.rad2deg(P.W_MAG)]
    mac = {"ApZf": f"{ZF:.2f}", "ApNtw": N_TW,
           **{f"ApEw{nm}": f"{med(N, 'ew'):.2f}" for nm, N in [("A", 1.4), ("B", 2.8), ("C", 5.6), ("D", 11.0), ("E", 22.0), ("Pin", None)]},
           **{f"ApEv{nm}": f"{med(N, 'ev'):.0f}" for nm, N in [("A", 1.4), ("B", 2.8), ("C", 5.6), ("D", 11.0), ("E", 22.0), ("Pin", None)]},
           **{f"ApCoc{nm}": f"{med(N, 'coc'):.0f}" for nm, N in [("A", 1.4), ("B", 2.8), ("C", 5.6), ("D", 11.0), ("E", 22.0)]},
           **{f"ApIn{nm}": f"{med(N, 'n_in'):.0f}" for nm, N in [("A", 1.4), ("B", 2.8), ("C", 5.6), ("D", 11.0), ("E", 22.0), ("Pin", None)]},
           "ApWidestOk": f"{min(ok):g}" if ok else "none"}
    config.write_macros(config.NUM / "mb_aperture_numbers.tex", mac, "experiments/sim_aperture.py")
    print(open(config.NUM / "mb_aperture_numbers.tex").read())


if __name__ == "__main__":
    main()
