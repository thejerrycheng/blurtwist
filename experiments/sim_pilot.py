"""Simulation study (paper Sec. 4, Table "sim" (mb_table.tex), Fig. "sim pilot", macros mb_numbers.tex): the 6-DoF
camera twist from ONE simulated motion-blurred frame, 12 random twists x 6 shutter times (1/250 ... 1/8 s).

Scene and rig: blurtwist/scene.py (Franka FR3 + camera, chess set, fairy lights); rendering: blurtwist/sim.py; estimator:
blurtwist/twist.py. Each twist has |v| = 0.15 m/s and |w| = 15 deg/s in a random direction; depth is the rendered depth
at mid-exposure (the robot's static scan of the scene). Three fits per frame:
  full    6-DoF with per-patch depth (ours)
  const   6-DoF with one depth for the whole frame (the median scene depth: no geometry from the robot)
  rot     rotation only (a single-frame visual gyroscope)
The linearisation d = tau J xi is checked against exact reprojection of the depth map on every frame.

    python experiments/sim_pilot.py          # about 3 min; seeded
Outputs: outputs/results/mb_pilot.json and mb_show.npz (for experiments/sim_report_figures.py, sim_validate.py),
outputs/numbers/mb_numbers.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402
from blurtwist import sim  # noqa: E402
from blurtwist.twist import (EXPOSURES, N_TWIST, PATCH, SEED, V_MAG, W_MAG, CX, CY, F, H, W, errs, jac,  # noqa: E402
                             local_blurs, solve_twist, texture_weight)


def main():
    rng = np.random.default_rng(SEED)
    r = mujoco.Renderer(sim.m, H, W)
    rd = mujoco.Renderer(sim.m, H, W)
    rd.enable_depth_rendering()
    Z = sim.depth_map(rd)
    Zc = float(np.median(Z))
    WT = texture_weight(sim.sharp(r, np.zeros(6), 0.0))
    unit = lambda a: a / np.linalg.norm(a)
    twists = [np.r_[V_MAG * unit(rng.normal(size=3)), W_MAG * unit(rng.normal(size=3))] for _ in range(N_TWIST)]

    yy, xx = np.mgrid[:H, :W]
    Jall = jac((xx - CX).ravel()[::97], (yy - CY).ravel()[::97], Z.ravel()[::97])
    MODELS = {"full": (list(range(6)), False), "const": (list(range(6)), True), "rot": ([3, 4, 5], False)}
    rows, strip = [], {}
    lin = []
    for tau in EXPOSURES:
        for k, xi in enumerate(twists):
            blur_px = tau * np.linalg.norm(Jall @ xi, axis=1)
            img, K = sim.blurred(r, xi, tau, np.percentile(blur_px, 99), rng)
            obs = local_blurs(img, Z, wt=WT)
            lin.append(sim.flow_check(r, Z, xi, tau))
            row = dict(tau=tau, twist=k, blur_med=float(np.median(blur_px)), blur_max=float(blur_px.max()),
                       K=K, n_patch=len(obs))
            for name, (cols, const) in MODELS.items():
                o = obs.copy()
                if const and len(o):
                    o[:, 4] = Zc
                est, inl = solve_twist(o, tau, cols, np.random.default_rng(SEED + 1), ) if len(o) else (np.zeros(6), np.zeros(0, bool))
                ev, ew = errs(est, xi)
                row[name] = dict(ev=ev, ew=ew, n_in=int(inl.sum()), est=est.tolist())
                if name == "full" and k == 0:
                    strip[f"1/{round(1 / tau)}"] = dict(img=img.astype(np.float32), obs=obs, inl=inl, est=est)
            rows.append(row)
            print(f"tau=1/{round(1 / tau):<4d} twist {k:2d}  blur med {row['blur_med']:5.1f}px  patches {len(obs):3d}"
                  f" | full dv {row['full']['ev']:6.1f} mm/s dw {row['full']['ew']:5.2f} deg/s (in {row['full']['n_in']:3d})"
                  f" | const dv {row['const']['ev']:6.1f} dw {row['const']['ew']:5.2f}"
                  f" | rot dw {row['rot']['ew']:5.2f}", flush=True)

    # ---- summary table
    summ = {}
    print("\nexposure  blur_med[px]  model   dv median (IQR) [mm/s]     dw median (IQR) [deg/s]   n")
    for tau in EXPOSURES:
        rr = [q for q in rows if q["tau"] == tau]
        bm = float(np.median([q["blur_med"] for q in rr]))
        summ[tau] = dict(blur=bm)
        for name in MODELS:
            ev, ew = np.array([q[name]["ev"] for q in rr]), np.array([q[name]["ew"] for q in rr])
            summ[tau][name] = dict(ev=np.percentile(ev, [25, 50, 75]).tolist(), ew=np.percentile(ew, [25, 50, 75]).tolist(),
                                   ev_max=float(ev.max()), ew_max=float(ew.max()))
            print(f"1/{round(1 / tau):<6d}  {bm:8.1f}      {name:5s}   {np.median(ev):6.1f} ({np.percentile(ev, 25):.1f}-{np.percentile(ev, 75):.1f})"
                  f"          {np.median(ew):5.2f} ({np.percentile(ew, 25):.2f}-{np.percentile(ew, 75):.2f})        {len(rr)}")
    lin = np.array(lin)
    print(f"\nlinearisation check (model vs exact reprojection): median {np.median(lin[:, 0]):.3f} px, "
          f"worst {lin[:, 0].max():.3f} px (flow median {np.median(lin[:, 1]):.1f} px)")

    json.dump(dict(rows=rows, v_mag=V_MAG, w_mag=W_MAG, n_twist=N_TWIST, patch=PATCH, f_px=F, z_med=Zc,
                   z_range=[float(np.percentile(Z, 2)), float(np.percentile(Z, 98))], seed=SEED),
              open(config.RES / "mb_pilot.json", "w"), indent=1)

    np.savez_compressed(config.RES / "mb_show.npz", Z=Z.astype(np.float32), xi=twists[0],
                        sharp=sim.sharp(r, twists[0], 0.0).astype(np.float32),
                        **{f"{a}|{b}": v for a, q in strip.items() for b, v in q.items()})

    # ---- macros
    best = min(EXPOSURES, key=lambda t: summ[t]["full"]["ew"][1] / np.rad2deg(W_MAG) + summ[t]["full"]["ev"][1] / (1e3 * V_MAG))
    ref = 1 / 30
    mac = {
        "MbNtwist": N_TWIST, "MbNframes": len(rows), "MbVmag": f"{V_MAG:.2f}", "MbWmag": f"{np.rad2deg(W_MAG):.0f}",
        "MbFpx": f"{F:.0f}", "MbPatch": PATCH,
        "MbZlo": f"{np.percentile(Z, 2):.1f}", "MbZhi": f"{np.percentile(Z, 98):.1f}",
        "MbRefBlur": f"{summ[ref]['blur']:.0f}",
        "MbRefEw": f"{summ[ref]['full']['ew'][1]:.2f}", "MbRefEv": f"{summ[ref]['full']['ev'][1]:.0f}",
        "MbRefEwPct": f"{100 * summ[ref]['full']['ew'][1] / np.rad2deg(W_MAG):.0f}",
        "MbRefEvPct": f"{100 * summ[ref]['full']['ev'][1] / (1e3 * V_MAG):.0f}",
        "MbRefEwWorst": f"{summ[ref]['full']['ew_max']:.1f}", "MbRefEvWorst": f"{summ[ref]['full']['ev_max']:.0f}",
        "MbRefEwRot": f"{summ[ref]['rot']['ew'][1]:.1f}", "MbRefEwConst": f"{summ[ref]['const']['ew'][1]:.1f}",
        "MbRefEvConst": f"{summ[ref]['const']['ev'][1]:.0f}",
        "MbBestShutter": f"1/{round(1 / best)}", "MbBestBlur": f"{summ[best]['blur']:.0f}",
        "MbBestEw": f"{summ[best]['full']['ew'][1]:.2f}", "MbBestEv": f"{summ[best]['full']['ev'][1]:.0f}",
        "MbFastBlur": f"{summ[EXPOSURES[0]]['blur']:.1f}", "MbFastEw": f"{summ[EXPOSURES[0]]['full']['ew'][1]:.1f}",
        "MbSlowBlur": f"{summ[EXPOSURES[-1]]['blur']:.0f}", "MbSlowEw": f"{summ[EXPOSURES[-1]]['full']['ew'][1]:.1f}",
        "MbSlowEv": f"{summ[EXPOSURES[-1]]['full']['ev'][1]:.0f}",
        "MbLinErr": f"{lin[:, 0].max():.2f}",
    }
    config.write_macros(config.NUM / "mb_numbers.tex", mac, "experiments/sim_pilot.py")
    print("\nwrote outputs/results/mb_pilot.json, outputs/results/mb_show.npz, outputs/numbers/mb_numbers.tex")


if __name__ == "__main__":
    main()
