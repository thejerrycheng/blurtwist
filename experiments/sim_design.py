"""Designing the robot's motion for the exposure, in simulation (paper Sec. 4 "designed motion", macros
mb_design_numbers.tex).

D1  The robot draws the aperture. A stopped-down lens (f/22) is carried over a small path in the lens plane during one
    long exposure while it keeps aiming at the subject (pivot at the focus distance). The path acts as the aperture:
    a filled spiral of radius 18 mm gives the depth of field of a 36 mm aperture (f/1.4 at 50 mm), a heart-shaped
    path gives heart bokeh. Rendered as the mean over path samples of off-axis pinhole views registered at z_f.
D2  Coded motion. The same camera path during the exposure, travelled (a) at constant speed (box blur, spectral zeros)
    or (b) accelerating from rest (kernel ~ 1/sqrt(position), no zeros), then deblurred by Richardson-Lucy with the
    known kernel. Same exposure, same path length, same noise.

Outputs: outputs/assets/design/{orbit_*,coded_*}.jpg, outputs/results/mb_design.json,
outputs/numbers/mb_design_numbers.tex. Seeded. Usage: python experiments/sim_design.py   (about 10 min)
"""
import json
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, sim  # noqa: E402
from blurtwist import scene as S  # noqa: E402
from blurtwist import twist as P  # noqa: E402
import sim_cinema as C  # noqa: E402  (blur field, warp, PSNR, the study's twists)
import sim_aperture as AP  # noqa: E402  (aperture sampling)

PA = config.ASSETS / "design"
PA.mkdir(parents=True, exist_ok=True)
m, d, CAM = sim.m, sim.d, sim.CAM
ZF = float(sim.info["z_king"])
R_ORBIT = 0.018                       # m: path radius = half the synthetic aperture
TAU = 1 / 15


def save(x, name):
    Image.fromarray((np.clip(P.tonemap(x), 0, 1) * 255).astype(np.uint8)).save(PA / name, quality=93)


def lens_frame(r, uv, rng):
    """Mean of off-axis pinhole views at lens-plane points uv [m], registered at depth ZF, plus sensor noise."""
    acc = 0
    sim.set_cam(np.zeros(6), 0.0)
    for u, v in uv:
        m.cam_pos[CAM] = S.LENS + S.RIGHT * u + S.UPV * v
        m.cam_intrinsic[CAM, 2:4] = [-S.F_LEN * u / ZF, -S.F_LEN * v / ZF]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=CAM, scene_option=sim.OPT)
        acc = acc + (r.render() / 255.0) ** 2.2
    m.cam_pos[CAM] = S.LENS; m.cam_intrinsic[CAM, 2:4] = 0
    x = acc / len(uv)
    return (rng.poisson(np.clip(x, 0, None) * P.PHOTONS) + rng.normal(0, P.READ, x.shape)) / P.PHOTONS


def heart(n, rng):
    t = np.linspace(0, 2 * np.pi, 400)
    poly = np.c_[16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)] / 17.0
    path, pts = MPath(poly), []
    while len(pts) < n:
        q = rng.uniform(-1, 1, (4 * n, 2))
        pts += list(q[path.contains_points(q)])
    return np.array(pts[:n])


def orbit(r, rng):
    n = 3000
    still = lens_frame(r, AP.disk(60, rng) * (AP.FOCAL_M / 22) / 2, rng)             # f/22, camera at rest
    disc = lens_frame(r, AP.disk(n, rng) * R_ORBIT, rng)                              # f/22 carried over a filled spiral
    hrt = lens_frame(r, heart(n, rng) * R_ORBIT, rng)                                 # ... over a heart
    save(still, "orbit_still.jpg"); save(disc, "orbit_disc.jpg"); save(hrt, "orbit_heart.jpg")
    return dict(radius_m=R_ORBIT, equivalent_f=AP.FOCAL_M / (2 * R_ORBIT), n=n, zf=ZF)


def kernel_op(L, dx, dy, pos):
    acc = 0
    for p in pos:
        acc = acc + C.warp(L, C.XX - p * dx, C.YY - p * dy)
    return acc / len(pos)


def rl(B, dx, dy, pos, iters=30):
    B = np.clip(B, 1e-4, None)
    L = B.copy()
    for _ in range(iters):
        L = L * kernel_op(B / np.clip(kernel_op(L, dx, dy, pos), 1e-4, None), dx, dy, -pos)      # adjoint: mirrored kernel
    return L


def coded(r, Z, rng):
    rows = []
    TW = C.twists()[:6]
    for k, xi in enumerate(TW):
        dx, dy = C.blur_field(xi, TAU, Z)
        L99 = float(np.percentile(np.hypot(dx, dy), 99))
        n = int(2 * np.ceil(L99) + 1)
        u = (np.arange(n) + 0.5) / n
        profiles = {"box": u - 0.5, "coded": u ** 2 - 1 / 3}          # positions along the path, each with zero mean
        sharp = sim.sharp(r, xi, 0.0)
        row = dict(twist=k, blur=float(np.median(np.hypot(dx, dy))))
        for name, pos in profiles.items():
            acc = 0
            for p in pos:
                acc = acc + sim.sharp(r, xi, TAU * p)
            B = acc / n
            B = (rng.poisson(np.clip(B, 0, None) * P.PHOTONS) + rng.normal(0, P.READ, B.shape)) / P.PHOTONS
            kp = pos[np.linspace(0, n - 1, int(np.ceil(L99)) | 1).round().astype(int)]
            D = rl(B, dx, dy, kp)
            row[name] = dict(blurred=C.psnr(B, sharp), deblurred=C.psnr(D, sharp))
            if k == 0:
                save(B, f"coded_{name}_blurred.jpg"); save(D, f"coded_{name}_deblur.jpg"); save(sharp, "coded_sharp.jpg")
        rows.append(row)
        print(f"D2 twist {k} blur {row['blur']:.0f}px | constant speed: {row['box']['blurred']:.2f} -> {row['box']['deblurred']:.2f} dB"
              f" | accelerating: {row['coded']['blurred']:.2f} -> {row['coded']['deblurred']:.2f} dB", flush=True)
    return rows


def main():
    rng = np.random.default_rng(P.SEED + 33)
    r = mujoco.Renderer(m, P.H, P.W)
    rd = mujoco.Renderer(m, P.H, P.W); rd.enable_depth_rendering()
    Z = sim.depth_map(rd)
    d2 = coded(r, Z, rng)
    d1 = orbit(r, rng)
    json.dump(dict(orbit=d1, coded=d2, tau=TAU), open(config.RES / "mb_design.json", "w"), indent=1)
    med = lambda n, k: float(np.median([q[n][k] for q in d2]))
    print(f"\nD2 medians: constant speed {med('box', 'blurred'):.2f} -> {med('box', 'deblurred'):.2f} dB; accelerating {med('coded', 'blurred'):.2f} -> {med('coded', 'deblurred'):.2f} dB")
    config.write_macros(config.NUM / "mb_design_numbers.tex",
                        {"DsBox": f"{med('box', 'deblurred'):.1f}", "DsCoded": f"{med('coded', 'deblurred'):.1f}",
                         "DsGain": f"{med('coded', 'deblurred') - med('box', 'deblurred'):.1f}", "DsEqF": f"{d1['equivalent_f']:.1f}"},
                        "experiments/sim_design.py")
    print("orbit:", d1)


if __name__ == "__main__":
    main()
