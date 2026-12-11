"""Validations of the estimator in simulation (paper Sec. 4 "validation", macros mb_validate_numbers.tex), on top of the
simulation study (experiments/sim_pilot.py).

  V1  depth error      the robot's depth is exact in the pilot. Here the per-patch depth is corrupted before the fit:
                       (a) one global scale error, (b) independent log-normal noise per patch.
  V2  covariance       Eq. (cov) of the paper, Cov = sigma_d^2 (A^T A)^-1 over the inliers with sigma_d from the
                       inlier residuals, against the actual error of each frame.
  V3  trial count      bootstrap 95 % interval of the pilot's median errors (12 twists per shutter), from
                       mb_pilot.json; no new rendering.

Frames: the pilot's 12 twists at 1/30 and 1/15 s (24 frames), re-rendered with a different noise seed.
Outputs: outputs/results/mb_validate.json, outputs/figures/mb_validate.pdf, outputs/numbers/mb_validate_numbers.tex
Usage: python experiments/sim_validate.py        (about 1.5 min)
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
from blurtwist import config, sim, style as mb_style  # noqa: E402
from blurtwist import twist as P  # noqa: E402

SEED = 7
TAUS = [1 / 30, 1 / 15]
SCALES = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]          # global depth scale error
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.4]                         # per-patch log-normal depth noise
N_DRAW = 5                                                  # noise draws per frame for V1(b)
med = lambda a: float(np.median(a))


def fit(obs, tau):
    return P.solve_twist(obs, tau, list(range(6)), np.random.default_rng(P.SEED + 1))


def predicted_sigma(obs, inl, est, tau):
    """sigma of |v| (mm/s) and |w| (deg/s) from Cov = s^2 (A^T A)^-1 over the inliers; s from their residuals."""
    o = obs[inl]
    A = tau * P.jac(o[:, 0], o[:, 1], o[:, 4])                      # (n,2,6)
    pr = A @ est
    s = np.sign(np.einsum("ni,ni->n", pr, o[:, 2:4])); s[s == 0] = 1
    res = o[:, 2:4] - s[:, None] * pr
    dof = 2 * len(o) - 6
    if dof <= 0:
        return np.nan, np.nan, np.nan
    s2 = float((res ** 2).sum() / dof)
    C = s2 * np.linalg.inv(np.einsum("nij,nik->jk", A, A))
    return 1e3 * np.sqrt(np.trace(C[:3, :3])), np.rad2deg(np.sqrt(np.trace(C[3:, 3:]))), np.sqrt(s2)


def main():
    rng = np.random.default_rng(P.SEED)                              # same twists as the pilot
    unit = lambda a: a / np.linalg.norm(a)
    twists = [np.r_[P.V_MAG * unit(rng.normal(size=3)), P.W_MAG * unit(rng.normal(size=3))] for _ in range(P.N_TWIST)]
    nrng = np.random.default_rng(SEED)
    r = mujoco.Renderer(sim.m, P.H, P.W)
    rd = mujoco.Renderer(sim.m, P.H, P.W); rd.enable_depth_rendering()
    Z = sim.depth_map(rd)
    WT = P.texture_weight(sim.sharp(r, np.zeros(6), 0.0))
    yy, xx = np.mgrid[:P.H, :P.W]
    Jall = P.jac((xx - P.CX).ravel()[::97], (yy - P.CY).ravel()[::97], Z.ravel()[::97])

    v1a, v1b, v2 = {g: [] for g in SCALES}, {s: [] for s in SIGMAS}, []
    for tau in TAUS:
        for k, xi in enumerate(twists):
            blur_px = tau * np.linalg.norm(Jall @ xi, axis=1)
            img, _ = sim.blurred(r, xi, tau, np.percentile(blur_px, 99), nrng)
            obs = P.local_blurs(img, Z, wt=WT)
            est, inl = fit(obs, tau)
            ev, ew = P.errs(est, xi)
            sv, sw, sd = predicted_sigma(obs, inl, est, tau)
            v2.append(dict(tau=tau, twist=k, ev=ev, ew=ew, sv=sv, sw=sw, sigma_d=sd, n_in=int(inl.sum()), n=len(obs)))
            for g in SCALES:
                o = obs.copy(); o[:, 4] *= 1 + g
                v1a[g].append(P.errs(fit(o, tau)[0], xi))
            for s in SIGMAS:
                for _ in range(N_DRAW if s > 0 else 1):
                    o = obs.copy(); o[:, 4] *= np.exp(nrng.normal(0, s, len(o)))
                    v1b[s].append(P.errs(fit(o, tau)[0], xi))
            print(f"tau=1/{round(1 / tau)} twist {k:2d}: dv {ev:6.1f} mm/s (pred {sv:5.1f})  dw {ew:5.2f} deg/s (pred {sw:4.2f})  sigma_d {sd:.2f} px", flush=True)

    # ---- V3: bootstrap interval of the pilot medians
    J = json.load(open(config.result("mb_pilot.json")))
    brng = np.random.default_rng(SEED)
    v3 = {}
    for tau in P.EXPOSURES:
        rr = [q["full"] for q in J["rows"] if abs(q["tau"] - tau) < 1e-9]
        out = {}
        for key in ("ew", "ev"):
            a = np.array([q[key] for q in rr])
            b = np.median(a[brng.integers(0, len(a), (5000, len(a)))], axis=1)
            out[key] = [float(np.median(a)), *np.percentile(b, [2.5, 97.5]).tolist()]
        v3[f"1/{round(1 / tau)}"] = out

    # ---- summary
    print("\nV1a global depth scale error -> median dv [mm/s], dw [deg/s]  (24 frames)")
    S1a = {g: (med([e[0] for e in v]), med([e[1] for e in v])) for g, v in v1a.items()}
    for g, (a, b) in S1a.items():
        print(f"  {100 * g:+5.0f} %   {a:6.1f}   {b:5.2f}")
    print("V1b per-patch depth noise (log-normal sigma) -> median dv, dw")
    S1b = {s: (med([e[0] for e in v]), med([e[1] for e in v]), len(v)) for s, v in v1b.items()}
    for s, (a, b, n) in S1b.items():
        print(f"  {100 * s:5.0f} %   {a:6.1f}   {b:5.2f}   (n={n})")
    ok = [q for q in v2 if np.isfinite(q["sv"])]
    rv, rw = np.array([q["ev"] / q["sv"] for q in ok]), np.array([q["ew"] / q["sw"] for q in ok])
    print(f"V2 actual / predicted error over {len(ok)} frames: v median {np.median(rv):.2f} (IQR {np.percentile(rv, 25):.2f}-{np.percentile(rv, 75):.2f}), "
          f"w median {np.median(rw):.2f} (IQR {np.percentile(rw, 25):.2f}-{np.percentile(rw, 75):.2f}); within 2 sigma: v {np.mean(rv < 2):.0%}, w {np.mean(rw < 2):.0%}; "
          f"sigma_d median {med([q['sigma_d'] for q in ok]):.2f} px")
    print("V3 bootstrap 95 % interval of the pilot medians")
    for k, o in v3.items():
        print(f"  {k:6s}  dw {o['ew'][0]:6.2f} [{o['ew'][1]:.2f}, {o['ew'][2]:.2f}] deg/s   dv {o['ev'][0]:7.1f} [{o['ev'][1]:.1f}, {o['ev'][2]:.1f}] mm/s")

    json.dump(dict(seed=SEED, taus=TAUS, n_frames=len(v2), n_draw=N_DRAW,
                   depth_scale={str(g): dict(ev=[e[0] for e in v], ew=[e[1] for e in v]) for g, v in v1a.items()},
                   depth_noise={str(s): dict(ev=[e[0] for e in v], ew=[e[1] for e in v]) for s, v in v1b.items()},
                   covariance=v2, bootstrap=v3), open(config.RES / "mb_validate.json", "w"), indent=1)

    # ---- figure
    mb_style.apply()
    C1, C2, INK = mb_style.OURS, mb_style.MUTED, mb_style.INK
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.7), constrained_layout=True)
    for a, (xs, S, xl, ttl) in zip(ax[:2], [([100 * g for g in SCALES], S1a, "global depth scale error (%)", "(a) one scale error on all depths"),
                                             ([100 * s for s in SIGMAS], S1b, "per-patch depth noise, log-normal $\\sigma$ (%)", "(b) independent noise per patch")]):
        vals = list(S.values())
        a.plot(xs, [v[1] / np.rad2deg(P.W_MAG) * 100 for v in vals], "o-", color=C1, label="angular velocity")
        a.plot(xs, [v[0] / (1e3 * P.V_MAG) * 100 for v in vals], "s-", color=C2, label="linear velocity")
        a.set_xlabel(xl); a.set_ylabel("median error (% of true speed) $\\downarrow$"); a.set_title(ttl, loc="left"); a.set_ylim(0, None)
    ax[0].legend(frameon=False)
    a = ax[2]
    a.loglog([q["sw"] for q in ok], [q["ew"] for q in ok], "o", color=C1, ms=4, label="angular (deg/s)")
    a.loglog([q["sv"] for q in ok], [q["ev"] for q in ok], "s", color=C2, ms=4, label="linear (mm/s)")
    lim = [min(a.get_xlim()[0], a.get_ylim()[0]), max(a.get_xlim()[1], a.get_ylim()[1])]
    a.plot(lim, lim, "--", color=INK, lw=0.8, label="actual = predicted")
    a.set_xlabel("predicted $1\\sigma$ error"); a.set_ylabel("actual error"); a.set_title("(c) predicted against actual error", loc="left"); a.legend(frameon=False)
    fig.savefig(config.FIG / "mb_validate.pdf", bbox_inches="tight", pad_inches=0.01)

    # ---- macros for the paper
    b30 = v3["1/30"]
    M = dict(VdN=len(v2), VdDraw=N_DRAW,
             VdBaseEw=f"{S1b[0.0][1]:.2f}", VdBaseEv=f"{S1b[0.0][0]:.0f}",
             VdNoiseTenEw=f"{S1b[0.1][1]:.2f}", VdNoiseTenEv=f"{S1b[0.1][0]:.0f}",
             VdNoiseTwentyEw=f"{S1b[0.2][1]:.2f}", VdNoiseTwentyEv=f"{S1b[0.2][0]:.0f}",
             VdNoiseFortyEw=f"{S1b[0.4][1]:.2f}", VdNoiseFortyEv=f"{S1b[0.4][0]:.0f}",
             VdScaleTenEw=f"{max(S1a[-0.1][1], S1a[0.1][1]):.2f}", VdScaleTenEv=f"{max(S1a[-0.1][0], S1a[0.1][0]):.0f}",
             VdScaleTwentyEw=f"{max(S1a[-0.2][1], S1a[0.2][1]):.2f}", VdScaleTwentyEv=f"{max(S1a[-0.2][0], S1a[0.2][0]):.0f}",
             VdCovRv=f"{np.median(rv):.1f}", VdCovRw=f"{np.median(rw):.1f}", VdCovInV=f"{100 * np.mean(rv < 2):.0f}", VdCovInW=f"{100 * np.mean(rw < 2):.0f}",
             VdSigmaD=f"{med([q['sigma_d'] for q in ok]):.2f}",
             VdCiEwLo=f"{b30['ew'][1]:.2f}", VdCiEwHi=f"{b30['ew'][2]:.2f}", VdCiEvLo=f"{b30['ev'][1]:.0f}", VdCiEvHi=f"{b30['ev'][2]:.0f}")
    config.write_macros(config.NUM / "mb_validate_numbers.tex", M, "experiments/sim_validate.py")
    print("wrote outputs/results/mb_validate.json, outputs/figures/mb_validate.pdf, outputs/numbers/mb_validate_numbers.tex")


if __name__ == "__main__":
    main()
