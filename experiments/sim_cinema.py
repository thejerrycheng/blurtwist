"""What the robot's known motion buys a cinema camera, in simulation (paper Sec. 4 "applications", macros
mb_cinema_numbers.tex; scene/rig from blurtwist/scene.py).

E1  Burst in the dark (cf. HDR+ [Hasinoff 2016]): N short noisy frames from a moving camera
    are merged after alignment by (a) the robot's poses + scene depth, or (b) coarse-to-fine tile alignment estimated
    from the noisy frames themselves. Same robust merge for both. Sweep over light level.
E2  Fix the take in post: non-blind Richardson-Lucy deblurring with the spatially varying blur d(x) = tau J(x,Z) xi,
    where xi is (a) the robot's twist or (b) the twist BlurTwist estimated from the same blurred frame.
E3  Depth from blur under a known move (the idea of VibES [Polizzi 2026]: a known induced motion makes parallax a
    depth signal): with xi known and purely translational, each patch's blur length gives its depth.

Outputs: outputs/figures/{mb_burst,mb_deblur,mb_depth}.pdf, outputs/numbers/{mb_cinema_numbers,mb_burst_table}.tex,
outputs/results/mb_cinema.json (+ mb_cinema_show.npz). Seeded.
Usage: python experiments/sim_cinema.py [e1] [e2] [e3]   (all three by default; a subset reruns those and takes the
others from the last local run)
"""
import json
import sys
from pathlib import Path
import numpy as np
import mujoco
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.ndimage import map_coordinates, gaussian_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, sim, style as mb_style  # noqa: E402
from blurtwist import twist as P  # noqa: E402

OUT = config.FIG
W, H, F, CX, CY = P.W, P.H, P.F, P.CX, P.CY
YY, XX = np.mgrid[:H, :W].astype(np.float64)
mb_style.apply()
AMBER, INK, DIM, BLUE = mb_style.OURS, mb_style.INK, mb_style.MUTED, mb_style.BASE


def twists():
    rng = np.random.default_rng(P.SEED)
    u = lambda a: a / np.linalg.norm(a)
    return [np.r_[P.V_MAG * u(rng.normal(size=3)), P.W_MAG * u(rng.normal(size=3))] for _ in range(P.N_TWIST)]


def warp(img, sx, sy):
    """img sampled at (sx, sy) [pixel coords], bilinear."""
    return cv2.remap(img.astype(np.float32), sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def psnr(a, b, mask=None):
    """PSNR of display-referred images (same tone map for both), optionally over a pixel mask."""
    e = (P.tonemap(a) - P.tonemap(b)) ** 2
    return float(-10 * np.log10(np.mean(e[mask] if mask is not None else e)))


def textured(clean):
    """Pixels near image structure: the frame is ~80% black wall, where alignment cannot matter."""
    g = gaussian_filter(P.tonemap(clean).mean(-1), 1.0)
    mag = np.hypot(*np.gradient(g))
    return uniform_filter((mag > np.percentile(mag, 90)).astype(float), 9) > 0.15


def noisy(x, photons, rng):
    return (rng.poisson(np.clip(x, 0, None) * photons) + rng.normal(0, P.READ, x.shape)) / photons


# ============================================================ E1: burst in the dark
NB, FPS = 9, 30.0
MERGE_C = 8.0                                    # rejection strength of the merge (the tuning constant c of HDR+)
LEVELS = [4000, 1000, 300, 100, 30, 10]          # e- at unit radiance


def robot_coords(Z, xi, t):
    """Where each reference pixel (t=0) lands in the frame taken at time t, from the known pose and reference depth."""
    R, p = P.exp_twist(xi, t)
    X = np.stack([(XX - CX) * Z / F, (YY - CY) * Z / F, Z], -1)
    Xk = (X - p) @ R                                   # R^T (X - p)
    return F * Xk[..., 0] / Xk[..., 2] + CX, F * Xk[..., 1] / Xk[..., 2] + CY


def xcorr_shift(a, b, search):
    """Integer shift s (dx, dy) such that b(x + s) ~ a(x), from windowed zero-mean cross-correlation."""
    n0, n1 = a.shape
    w = np.outer(np.hanning(n0), np.hanning(n1))
    A, B = np.fft.rfft2((a - a.mean()) * w), np.fft.rfft2((b - b.mean()) * w)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(A) * B, s=a.shape))
    cy, cx = n0 // 2, n1 // 2
    s = int(min(search, cy - 1, cx - 1))
    win = c[cy - s:cy + s + 1, cx - s:cx + s + 1]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    return ix - s, iy - s


def image_align(ref, frame):
    """HDR+-style alignment from the images alone: global shift, then tile refinement at 256/128/64 px.
    Returns sampling coordinates (sx, sy) of the frame for every reference pixel."""
    g = lambda im: gaussian_filter(im.mean(-1), 2.0)
    gr, gf = g(ref), g(frame)
    d = 4
    lo = lambda im: im[:H // d * d, :W // d * d].reshape(H // d, d, W // d, d).mean((1, 3))
    dx, dy = xcorr_shift(lo(gr), lo(gf), 40)
    fx, fy = np.full((H, W), float(dx * d)), np.full((H, W), float(dy * d))
    for tile, search in [(256, 24), (128, 12), (64, 6)]:
        cur = map_coordinates(gf, [YY + fy, XX + fx], order=1, mode="nearest")
        ys = list(range(0, H - tile + 1, tile // 2)); xs = list(range(0, W - tile + 1, tile // 2))
        gx, gy = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
        for i, y0 in enumerate(ys):
            for j, x0 in enumerate(xs):
                gx[i, j], gy[i, j] = xcorr_shift(gr[y0:y0 + tile, x0:x0 + tile], cur[y0:y0 + tile, x0:x0 + tile], search)
        # tile centres -> dense field (bilinear), held constant outside the outer tile centres
        ci = np.clip((YY - (ys[0] + tile / 2)) / (tile / 2), 0, len(ys) - 1)
        cj = np.clip((XX - (xs[0] + tile / 2)) / (tile / 2), 0, len(xs) - 1)
        fx = fx + map_coordinates(gx, [ci, cj], order=1, mode="nearest")
        fy = fy + map_coordinates(gy, [ci, cj], order=1, mode="nearest")
    return XX + fx, YY + fy


def robust_merge(ref, aligned, photons):
    """Reference plus aligned frames, each down-weighted per pixel (5 px window) where it disagrees with the reference
    by more than the noise allows: occlusions, highlights that move with the view, and misalignment are rejected."""
    box = lambda im: uniform_filter(im, 5)
    num, den = ref.copy(), np.ones((H, W, 1))
    for a in aligned:
        D = box(((a - ref) ** 2).mean(-1))
        var = (np.clip(box((0.5 * (a + ref)).mean(-1)), 0, None) * photons + P.READ ** 2) / photons ** 2
        w = 1.0 / (1.0 + MERGE_C * np.clip(D - 2 * var, 0, None) / (2 * var))
        num += w[..., None] * a; den += w[..., None]
    return num / den


def burst(r, Z, TW, rng):
    res, show = [], None
    ts = (np.arange(NB) - NB // 2) / FPS
    for k, xi in enumerate(TW[:6]):
        clean = [sim.sharp(r, xi, t) for t in ts]
        ref_clean = clean[NB // 2]
        tex = textured(ref_clean)
        for ph in LEVELS:
            fr = [noisy(c, ph, rng) for c in clean]
            ref = fr[NB // 2]
            others = [(f, t) for f, t in zip(fr, ts) if t != 0]
            rc = [robot_coords(Z, xi, t) for f, t in others]
            ic = [image_align(ref, f) for f, t in others]
            rob = robust_merge(ref, [warp(f, *c) for (f, t), c in zip(others, rc)], ph)
            img = robust_merge(ref, [warp(f, *c) for (f, t), c in zip(others, ic)], ph)
            epe = float(np.median([np.median(np.hypot(a[0] - b[0], a[1] - b[1])[tex]) for a, b in zip(ic, rc)]))   # image vs pose alignment
            row = dict(twist=k, photons=ph, single=psnr(ref, ref_clean), image=psnr(img, ref_clean), robot=psnr(rob, ref_clean),
                       single_t=psnr(ref, ref_clean, tex), image_t=psnr(img, ref_clean, tex), robot_t=psnr(rob, ref_clean, tex), epe=epe)
            res.append(row)
            print(f"E1 twist {k} photons {ph:5d}: whole frame single {row['single']:5.2f} image {row['image']:5.2f} robot {row['robot']:5.2f} dB | "
                  f"textured single {row['single_t']:5.2f} image {row['image_t']:5.2f} robot {row['robot_t']:5.2f} dB | image-alignment error {epe:5.2f} px", flush=True)
            if k == 0 and ph == 30:
                show = dict(single=ref, image=img, robot=rob, clean=ref_clean)
    return res, show


# ============================================================ E2: deblur with the known / estimated twist
def blur_field(xi, tau, Z):
    d = tau * P.jac((XX - CX).ravel(), (YY - CY).ravel(), Z.ravel()) @ xi
    return d[:, 0].reshape(H, W), d[:, 1].reshape(H, W)


def blur_op(L, dx, dy):
    """A L: average of L along the blur segment at each pixel (symmetric in s, so A^T ~ A)."""
    K = int(np.ceil(np.hypot(dx, dy).max())) | 1
    acc = 0
    for s in np.linspace(-0.5, 0.5, K):
        acc = acc + warp(L, XX - s * dx, YY - s * dy)
    return acc / K


def richardson_lucy(B, dx, dy, iters=30):
    B = np.clip(B, 1e-4, None)
    L = B.copy()
    for _ in range(iters):
        L = L * blur_op(B / np.clip(blur_op(L, dx, dy), 1e-4, None), dx, dy)
    return L


def deblur(r, Z, TW, rng):
    res, show = [], None
    WT = P.texture_weight(sim.sharp(r, np.zeros(6), 0.0))
    for tau in (1 / 30, 1 / 15):
        for k, xi in enumerate(TW[:6]):
            bl = tau * np.linalg.norm(P.jac((XX - CX).ravel()[::97], (YY - CY).ravel()[::97], Z.ravel()[::97]) @ xi, axis=1)
            B, _ = sim.blurred(r, xi, tau, np.percentile(bl, 99), rng)
            sharp = sim.sharp(r, xi, 0.0)
            est, inl = P.solve_twist(P.local_blurs(B, Z, wt=WT), tau, list(range(6)), np.random.default_rng(P.SEED + 1))
            L_rob = richardson_lucy(B, *blur_field(xi, tau, Z))
            L_est = richardson_lucy(B, *blur_field(est, tau, Z))
            ev, ew = P.errs(est, xi)
            row = dict(tau=tau, twist=k, blur=float(np.median(bl)), blurred=psnr(B, sharp), est=psnr(L_est, sharp), robot=psnr(L_rob, sharp), ev=ev, ew=ew)
            res.append(row)
            print(f"E2 tau=1/{round(1 / tau)} twist {k}: blurred {row['blurred']:5.2f}  RL(est twist) {row['est']:5.2f}  RL(robot twist) {row['robot']:5.2f} dB"
                  f"   [twist err {ew:.2f} deg/s, {ev:.0f} mm/s]", flush=True)
            if k == 0 and abs(tau - 1 / 15) < 1e-9:
                show = dict(blurred=B, est=L_est, robot=L_rob, sharp=sharp)
    return res, show


# ============================================================ E3: depth from blur under a known translation
def depth_from_blur(r, Z, rng):
    """Ground truth for a patch = texture-weighted median depth: the depth of the content that makes the blur."""
    res, pts = [], []
    WT = P.texture_weight(sim.sharp(r, np.zeros(6), 0.0))
    win = lambda im, x, y: im[int(y + CY - 63.5):int(y + CY + 64.5), int(x + CX - 63.5):int(x + CX + 64.5)]
    dirs = {"x": [1, 0, 0], "y": [0, 1, 0], "xy": [0.7071, 0.7071, 0]}
    for tau in (1 / 30, 1 / 15):
        for name, dvec in dirs.items():
            xi = np.r_[0.25 * np.array(dvec), 0, 0, 0]
            a_all = tau * P.jac((XX - CX).ravel()[::97], (YY - CY).ravel()[::97], np.ones(len(Z.ravel()[::97]))) @ xi
            B, _ = sim.blurred(r, xi, tau, np.percentile(np.linalg.norm(a_all, axis=1) / Z.ravel()[::97], 99), rng)
            o = P.local_blurs(B, Z, wt=WT)
            a = tau * P.jac(o[:, 0], o[:, 1], np.ones(len(o))) @ xi          # blur at unit depth: d = a / Z
            inv = np.abs(np.einsum("ni,ni->n", a, o[:, 2:4])) / np.einsum("ni,ni->n", a, a)   # |a.d| / a.a  (sign-free)
            cosang = np.abs(np.einsum("ni,ni->n", a, o[:, 2:4])) / (np.linalg.norm(a, axis=1) * np.linalg.norm(o[:, 2:4], axis=1))
            ok = (cosang > 0.94) & (inv > 0)                                  # blur must lie along the predicted direction
            zt, ze = o[ok, 4], 1.0 / inv[ok]
            rel = np.abs(ze - zt) / zt
            # patches that straddle a depth edge have no single depth: report those with <10% depth spread separately
            spread = np.array([P.wquantile(win(Z, x, y), win(WT, x, y), 0.9) - P.wquantile(win(Z, x, y), win(WT, x, y), 0.1)
                               for x, y in o[ok, :2]]) / zt
            flat = spread < 0.10
            row = dict(tau=tau, dir=name, n=int(ok.sum()), n_all=int(len(o)), med=float(np.median(rel)), p75=float(np.percentile(rel, 75)),
                       n_flat=int(flat.sum()), med_flat=float(np.median(rel[flat])) if flat.any() else None)
            res.append(row)
            pts += [dict(tau=tau, zt=float(a_), ze=float(b_), flat=bool(c_)) for a_, b_, c_ in zip(zt, ze, flat)]
            print(f"E3 tau=1/{round(1 / tau)} move {name:2s}: {row['n']:3d}/{row['n_all']:3d} patches, median rel. depth error {100 * row['med']:.1f}%"
                  f" (single-depth patches: {row['n_flat']}, {100 * (row['med_flat'] or 0):.1f}%)", flush=True)
    return res, pts


# ============================================================ figures
CROP = (slice(20, 320), slice(430, 830))


def strip_fig(panels, plot, fn, gain=2.5):
    fig = plt.figure(figsize=(7.0, 1.7))
    gs = fig.add_gridspec(1, len(panels) + 1, width_ratios=[1] * len(panels) + [1.25], wspace=0.06, left=0.004, right=0.995, top=0.88, bottom=0.2)
    for i, (ttl, im) in enumerate(panels):
        a = fig.add_subplot(gs[i]); a.imshow(P.tonemap(im[CROP], gain), interpolation="nearest"); a.axis("off")
        a.set_title(ttl, fontsize=8, loc="left", pad=2)
    a = fig.add_subplot(gs[-1]); plot(a); a.tick_params(length=2, pad=1.5)
    pos = a.get_position(); a.set_position([pos.x0 + 0.055, pos.y0, pos.width - 0.055, pos.height])
    fig.savefig(OUT / fn, dpi=300); plt.close(fig)


def main():
    r = mujoco.Renderer(sim.m, H, W)
    rd = mujoco.Renderer(sim.m, H, W); rd.enable_depth_rendering()
    Z = sim.depth_map(rd)
    TW = twists()

    sel = set(sys.argv[1:]) or {"e1", "e2", "e3"}               # e.g. `sim_cinema.py e1` reruns one experiment, others come from the cache
    cj, cn = config.RES / "mb_cinema.json", config.RES / "mb_cinema_show.npz"
    old = json.load(open(cj)) if cj.exists() else {}
    oldn = dict(np.load(cn)) if cn.exists() else {}
    unpack = lambda tag: {k_[len(tag) + 1:]: v_.astype(np.float64) for k_, v_ in oldn.items() if k_.startswith(tag + "|")}
    e1, s1 = burst(r, Z, TW, np.random.default_rng(P.SEED + 7)) if "e1" in sel else (old["burst"], unpack("burst"))
    e2, s2 = deblur(r, Z, TW, np.random.default_rng(P.SEED + 8)) if "e2" in sel else (old["deblur"], unpack("deblur"))
    e3, pts = depth_from_blur(r, Z, np.random.default_rng(P.SEED + 9)) if "e3" in sel else (old["depth"], old["depth_pts"])
    json.dump(dict(burst=e1, deblur=e2, depth=e3, depth_pts=pts, n_burst=NB, fps=FPS, merge_c=MERGE_C), open(cj, "w"), indent=1)
    np.savez_compressed(cn, **{f"{tag}|{k_}": v_.astype(np.float32) for tag, sh in [("burst", s1), ("deblur", s2)] for k_, v_ in sh.items()})

    med = lambda rows, key: float(np.median([q[key] for q in rows]))
    # --- E1
    def p1(a):
        for key, col, lab, mk in [("single_t", DIM, "one frame", "s"), ("image_t", BLUE, "aligned from images", "^"), ("robot_t", AMBER, "aligned by robot pose", "o")]:
            y = [[q[key] for q in e1 if q["photons"] == ph] for ph in LEVELS]
            a.fill_between(LEVELS, [np.min(v) for v in y], [np.max(v) for v in y], color=col, alpha=0.22, lw=0)
            a.plot(LEVELS, [np.median(v) for v in y], color=col, marker=mk, ms=3.5, lw=1.3, label=lab)
        a.set_xscale("log"); a.set_xlabel("light level (e$^-$)", labelpad=1); a.set_ylabel("PSNR, textured (dB)" + mb_style.UP, labelpad=1)
        a.legend(frameon=False, fontsize=7, loc="lower right", handlelength=1.4, borderpad=0, labelspacing=0.25)
    if s1:
      strip_fig([("(a) one frame", s1["single"]), ("(b) images only", s1["image"]), ("(c) robot pose", s1["robot"]), ("(d) noise-free", s1["clean"])], p1, "mb_burst.pdf")
    # --- E2
    def p2(a):
        for j, tau in enumerate((1 / 30, 1 / 15)):
            rr = [q for q in e2 if abs(q["tau"] - tau) < 1e-9]
            for i, (key, col) in enumerate([("blurred", DIM), ("est", BLUE), ("robot", AMBER)]):
                v = [q[key] for q in rr]
                a.bar(j + (i - 1) * 0.26, np.median(v), 0.24, color=col, alpha=0.85, zorder=2, label=["blurred", "RL, estimated twist", "RL, robot twist"][i] if j == 0 else None)
                a.plot([j + (i - 1) * 0.26] * len(v), v, ".", ms=2.5, color=INK, alpha=0.55, zorder=3)
        lo = min(q["blurred"] for q in e2) - 1.5
        a.set_ylim(lo, max(q["robot"] for q in e2) + 10.5); a.set_xticks([0, 1]); a.set_xticklabels(["1/30 s", "1/15 s"]); a.set_ylabel("PSNR (dB)" + mb_style.UP, labelpad=1); a.grid(False, axis="x")
        a.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1, borderpad=0, labelspacing=0.25)
    if s2:   # cached run without stored frames: keep the existing figure
      strip_fig([("(a) blurred take, 1/15 s", s2["blurred"]), ("(b) RL, estimated twist", s2["est"]), ("(c) RL, robot twist", s2["robot"]), ("(d) sharp", s2["sharp"])], p2, "mb_deblur.pdf")
    # --- E3
    fig, a = plt.subplots(figsize=(2.6, 2.3))
    for tau, col, mk in [(1 / 30, DIM, "s"), (1 / 15, AMBER, "o")]:
        q = [p_ for p_ in pts if abs(p_["tau"] - tau) < 1e-9]
        a.plot([p_["zt"] for p_ in q if p_["flat"]], [p_["ze"] for p_ in q if p_["flat"]], mk, ms=2.6, color=col, mew=0, alpha=0.8, label=f"1/{round(1 / tau)} s")
        a.plot([p_["zt"] for p_ in q if not p_["flat"]], [p_["ze"] for p_ in q if not p_["flat"]], mk, ms=2.6, mfc="none", mec=col, mew=0.5, alpha=0.7)
    a.plot([0.3, 3.2], [0.3, 3.2], color=INK, lw=0.8, ls="--")
    a.set_xlim(0.3, 3.2); a.set_ylim(0.3, 3.2); a.set_aspect("equal")
    a.set_xlabel("true depth of the patch (m)", labelpad=1); a.set_ylabel("depth from blur (m)", labelpad=1); a.tick_params(length=2, pad=1.5)
    a.legend(frameon=False, fontsize=7, loc="upper left", title="filled: single-depth patch", title_fontsize=6.5)
    fig.tight_layout(pad=0.4); fig.savefig(OUT / "mb_depth.pdf"); plt.close(fig)

    # --- macros
    lv = lambda ph, key: med([q for q in e1 if q["photons"] == ph], key)
    dark = [ph for ph in LEVELS if lv(ph, "robot_t") - lv(ph, "image_t") > 1.0]
    d30 = [q for q in e2 if abs(q["tau"] - 1 / 30) < 1e-9]; d15 = [q for q in e2 if abs(q["tau"] - 1 / 15) < 1e-9]
    z30 = [q for q in e3 if abs(q["tau"] - 1 / 30) < 1e-9]; z15 = [q for q in e3 if abs(q["tau"] - 1 / 15) < 1e-9]
    flat = np.array([[p_["zt"], p_["ze"]] for p_ in pts if p_["flat"]]); allp = np.array([[p_["zt"], p_["ze"]] for p_ in pts])
    rel = lambda q: 100 * float(np.median(np.abs(q[:, 1] - q[:, 0]) / q[:, 0]))
    mac = {"CnNb": NB, "CnBright": LEVELS[0], "CnDark": 30, "CnDarkest": LEVELS[-1],
           "CnBGainDark": f"{lv(30, 'robot') - lv(30, 'single'):.1f}",
           "CnBGainBright": f"{lv(LEVELS[0], 'robot') - lv(LEVELS[0], 'single'):.1f}", "CnBGainImgDark": f"{lv(30, 'image') - lv(30, 'single'):.1f}",
           "CnDEstWorstA": f"{min(q['est'] - q['blurred'] for q in d30):.1f}",
           "CnDNbad": sum(1 for q in e2 if q['robot'] - q['est'] > 1.0), "CnDN": len(e2),
           "CnBGapMax": f"{max(lv(ph, 'robot_t') - lv(ph, 'image_t') for ph in LEVELS):.1f}",
           "CnBGapMaxAt": f"{max(LEVELS, key=lambda ph: lv(ph, 'robot_t') - lv(ph, 'image_t'))}",
           "CnBGapBright": f"{lv(LEVELS[0], 'robot_t') - lv(LEVELS[0], 'image_t'):.1f}", "CnBGapDarkest": f"{lv(LEVELS[-1], 'robot_t') - lv(LEVELS[-1], 'image_t'):.1f}",
           "CnBEpeBright": f"{lv(LEVELS[0], 'epe'):.2f}", "CnBEpeDarkest": f"{lv(LEVELS[-1], 'epe'):.1f}",
           "CnBCross": f"{max(dark) if dark else 0}",
           "CnDBlurA": f"{med(d30, 'blurred'):.1f}", "CnDEstA": f"{med(d30, 'est'):.1f}", "CnDRobA": f"{med(d30, 'robot'):.1f}",
           "CnDBlurB": f"{med(d15, 'blurred'):.1f}", "CnDEstB": f"{med(d15, 'est'):.1f}", "CnDRobB": f"{med(d15, 'robot'):.1f}",
           "CnDGainA": f"{med(d30, 'robot') - med(d30, 'blurred'):.1f}", "CnDGainB": f"{med(d15, 'robot') - med(d15, 'blurred'):.1f}",
           "CnDEstGainB": f"{med(d15, 'est') - med(d15, 'blurred'):.1f}",
           "CnDEstWorstB": f"{min(q['est'] - q['blurred'] for q in d15):.1f}",
           "CnZN": len(allp), "CnZNflat": len(flat), "CnZRel": f"{rel(allp):.0f}", "CnZRelFlat": f"{rel(flat):.0f}" if len(flat) else "n/a",
           "CnZRelA": f"{100 * np.median([q['med'] for q in z30]):.0f}", "CnZRelB": f"{100 * np.median([q['med'] for q in z15]):.0f}"}
    config.write_macros(config.NUM / "mb_cinema_numbers.tex", mac, "experiments/sim_cinema.py")

    print("\nE1 medians by light level: photons | whole-frame PSNR single/image/robot | textured PSNR single/image/robot | image-alignment error (px)")
    with open(config.NUM / "mb_burst_table.tex", "w") as f:
        f.write("% generated by experiments/sim_cinema.py -- do not edit\n")
        for ph in LEVELS:
            v = [lv(ph, k_) for k_ in ("single", "image", "robot", "single_t", "image_t", "robot_t", "epe")]
            print(f"   {ph:5d} | {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.2f} | {v[3]:6.2f} {v[4]:6.2f} {v[5]:6.2f} | {v[6]:5.2f}")
            f.write(f"{ph} & {v[0]:.1f} & {v[1]:.1f} & {v[2]:.1f} & {v[3]:.1f} & {v[4]:.1f} & {v[5]:.1f} & {v[6]:.2f} \\\\\n")
    print("E2 median PSNR (dB): shutter  blurred  RL(est)  RL(robot)")
    for nm, d in [("1/30", d30), ("1/15", d15)]:
        print(f"   {nm}   {med(d, 'blurred'):6.2f}   {med(d, 'est'):6.2f}   {med(d, 'robot'):6.2f}")
    print(f"E3 median relative depth error: all {rel(allp):.1f}% (n={len(allp)}), single-depth patches {rel(flat):.1f}% (n={len(flat)})")
    print(open(config.NUM / "mb_cinema_numbers.tex").read())


if __name__ == "__main__":
    main()
