"""BlurTwist estimator: the 6-DoF camera twist from ONE motion-blurred frame (classical, no learning).

Model. The camera moves with a constant body twist xi = (v, w) during the exposure tau. A static point at pixel
x = (x, y) (relative to the principal point) with depth Z moves on the image with velocity J(x, Z) xi, where J is the
2x6 image Jacobian (interaction matrix, OpenCV axes: x right, y down, z forward):

    J = [[-f/Z,    0, x/Z,      x y / f, -(f + x^2/f),  y],
         [   0, -f/Z, y/Z, f + y^2 / f,      -x y / f, -x]]

so a patch around x is blurred along the segment d = tau J(x, Z) xi (small-motion, first order in tau; the error of
this linearisation against exact reprojection is checked in experiments/sim_pilot.py).

Estimator.
  1. Per patch, the cepstrum of the blurred patch has a negative peak at +-d (a straight uniform blur multiplies the
     spectrum by a sinc; its zeros give a periodic ripple in log|P| whose period is d).
  2. Blur has no direction, so each patch gives d_i = s_i tau J_i xi with an unknown sign s_i = +-1.
  3. RANSAC on the sign-free constraint d_i^perp . J_i xi = 0 (linear, homogeneous), the scale from the blur lengths,
     then sign assignment and Huber IRLS on d_i = s_i tau J_i xi.
The global sign of xi is unobservable from one frame; errors are reported after the better global sign.

The image geometry (W, H, F, CX, CY) defaults to the simulated camera; real photos set it per frame with
blurtwist.real.set_camera, which rebinds these module attributes (always access them as twist.W etc.).
"""
import numpy as np

# ---- simulated camera (also the defaults of the estimator); see blurtwist/scene.py
SIM_W, SIM_H = 1280, 536              # 2.39:1 letterbox
SIM_FOVY = 26.0                       # deg, about a 50 mm lens on a cinema crop
W, H = SIM_W, SIM_H
F = (SIM_H / 2) / np.tan(np.deg2rad(SIM_FOVY) / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2

# ---- experiment design shared by the simulation and the real benchmark
SEED = 0
N_TWIST = 12
V_MAG, W_MAG = 0.15, np.deg2rad(15.0)     # nominal |v| m/s, |w| rad/s (errors are normalised by these)
EXPOSURES = [1 / 250, 1 / 125, 1 / 60, 1 / 30, 1 / 15, 1 / 8]
PATCH, STRIDE = 128, 64                   # cepstrum patch size and grid stride (px)
PHOTONS, READ = 4000.0, 2.0               # sensor model: e- at radiance 1.0, read noise e- (also the texture test)


def exp_twist(xi, t):
    """SE(3) exponential of the body twist xi=(v,w) over time t -> (R, p)."""
    v, w = xi[:3] * t, xi[3:] * t
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-9:
        return np.eye(3) + K, v
    R = np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
    V = np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * K @ K
    return R, V @ v


def jac(x, y, Z):
    """Image Jacobian: pixel velocity = J @ (v, w) for a static point at pixel (x,y) (rel. to centre), depth Z."""
    x, y, Z = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(Z)
    J = np.empty((len(x), 2, 6))
    J[:, 0] = np.c_[-F / Z, 0 * x, x / Z, x * y / F, -(F + x * x / F), y]
    J[:, 1] = np.c_[0 * x, -F / Z, y / Z, F + y * y / F, -x * y / F, -x]
    return J


def cepstrum_blur(p, rmin=2.5, rmax=None):
    """Local linear-blur vector of a patch from the cepstrum's negative peak. Returns (dx, dy), score.
    The score is the peak depth in robust standard deviations of the cepstrum (median / MAD)."""
    n = p.shape[0]
    rmax = rmax or n * 0.45
    w = np.hanning(n)
    g = (p - p.mean()) * np.outer(w, w)
    P = np.abs(np.fft.fft2(g)) ** 2
    C = np.fft.fftshift(np.real(np.fft.ifft2(np.log(P + 1e-3 * P.mean() + 1e-20))))
    yy, xx = np.mgrid[:n, :n] - n // 2
    rr = np.hypot(xx, yy)
    ok = (rr >= rmin) & (rr <= rmax) & ((yy > 0) | ((yy == 0) & (xx > 0)))     # one half-plane: the peak is symmetric
    Cm = np.where(ok, C, np.inf)
    iy, ix = np.unravel_index(np.argmin(Cm), C.shape)
    score = (np.median(C[ok]) - C[iy, ix]) / (1.4826 * np.median(np.abs(C[ok] - np.median(C[ok]))) + 1e-12)
    # centroid refinement of the (negative) peak in a 3x3 window
    ys, xs = slice(max(iy - 1, 0), iy + 2), slice(max(ix - 1, 0), ix + 2)
    wt = np.clip(np.median(C[ok]) - C[ys, xs], 0, None)
    if wt.sum() > 0:
        gy, gx = np.mgrid[ys, xs]
        return np.array([(wt * gx).sum() / wt.sum() - n // 2, (wt * gy).sum() / wt.sum() - n // 2]), score
    return np.array([ix - n // 2, iy - n // 2], float), score


def tonemap(x, gain=2.5):
    """ACES-style filmic tone map of linear radiance, then display gamma (for figures and display-referred PSNR)."""
    x = np.clip(x * gain, 0, None)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1) ** (1 / 2.2)


def texture_weight(sharp_img):
    """Where the scene has structure (from the robot's static scan of the scene: a sharp view at the mid-exposure pose).
    The blur of a patch is the blur of its textured content, so that content's depth is the depth that matters."""
    from scipy.ndimage import gaussian_filter, uniform_filter
    g = gaussian_filter(tonemap(sharp_img).mean(-1), 1.0)
    return uniform_filter(np.hypot(*np.gradient(g)), 5) + 1e-6


def wquantile(v, w, q):
    """Weighted quantile q of the values v with weights w."""
    i = np.argsort(v.ravel()); c = np.cumsum(w.ravel()[i])
    return float(v.ravel()[i][np.searchsorted(c, q * c[-1])])


def local_blurs(img, Z, min_score=6.0, wt=None):
    """Blur vectors on a patch grid. Returns centres (x,y rel. to principal point), d (px), depth, score.
    The patch depth is the median depth of the patch, weighted by scene texture `wt` when given."""
    lum = img.mean(-1)
    out = []
    for y0 in range(0, H - PATCH + 1, STRIDE):
        for x0 in range(0, W - PATCH + 1, STRIDE):
            p = lum[y0:y0 + PATCH, x0:x0 + PATCH]
            if p.std() < 3 * np.sqrt(READ ** 2 + p.mean() * PHOTONS) / PHOTONS:     # texture below noise
                continue
            dvec, sc = cepstrum_blur(p)
            if sc < min_score:
                continue
            zp = Z[y0:y0 + PATCH, x0:x0 + PATCH]
            z = np.median(zp) if wt is None else wquantile(zp, wt[y0:y0 + PATCH, x0:x0 + PATCH], 0.5)
            out.append([x0 + PATCH / 2 - 0.5 - CX, y0 + PATCH / 2 - 0.5 - CY, *dvec, z, sc])
    return np.array(out).reshape(-1, 6)


def local_blurs_ms(img, Z, wt=None, scales=(1, 2, 4), min_score=6.0):
    """Blur vectors from an image pyramid. At scale s the image is box-averaged by s, so a PATCH-px patch spans
    PATCH*s pixels and a blur of up to ~0.45*PATCH*s px fits inside it. Returns the columns of local_blurs plus the
    scale (column 6); positions and blur vectors are in full-resolution pixels. A blur vector found at scale s is
    quantised s times more coarsely, which solve_twist accounts for."""
    out = [np.zeros((0, 7))]
    if 1 in scales:
        o1 = local_blurs(img, Z, min_score, wt)
        out.append(np.c_[o1, np.ones(len(o1))])
    lum = img.mean(-1)
    for s in [q for q in scales if q > 1]:
        hs, ws = H // s, W // s
        box = lambda a: a[:hs * s, :ws * s].reshape(hs, s, ws, s).mean((1, 3))  # noqa: E731
        ls, zs = box(lum), Z[s // 2:hs * s:s, s // 2:ws * s:s]
        wts = box(wt) if wt is not None else None
        rows = []
        for y0 in sorted(set(list(range(0, hs - PATCH + 1, STRIDE // 2)) + [max(hs - PATCH, 0)])):
            for x0 in range(0, ws - PATCH + 1, STRIDE // 2):
                p = ls[y0:y0 + PATCH, x0:x0 + PATCH]
                if p.shape != (PATCH, PATCH) or p.std() < 3 * np.sqrt(READ ** 2 + p.mean() * PHOTONS) / PHOTONS / s:
                    continue
                dvec, sc = cepstrum_blur(p)
                if sc < min_score:
                    continue
                zp = zs[y0:y0 + PATCH, x0:x0 + PATCH]
                z = np.median(zp) if wts is None else wquantile(zp, wts[y0:y0 + PATCH, x0:x0 + PATCH], 0.5)
                c = lambda v0: (v0 + PATCH / 2 - 0.5) * s + (s - 1) / 2  # noqa: E731
                rows.append([c(x0) - CX, c(y0) - CY, dvec[0] * s, dvec[1] * s, z, sc, s])
        out.append(np.array(rows).reshape(-1, 7))
    return np.vstack(out)


def solve_twist(obs, tau, cols, rng, thr=1.5, iters=400):
    """Sign-free robust fit of d_i = +- tau J_i xi on the twist components `cols`. Returns xi (6,), inlier mask.
    If obs has a 7th column (pyramid scale s), residuals are measured in units of that scale's pixel."""
    n = len(obs)
    k = len(cols)
    xi = np.zeros(6)
    if n < k + 2:
        return xi, np.zeros(n, bool)
    Jf = tau * jac(obs[:, 0], obs[:, 1], obs[:, 4])[:, :, cols]        # (n,2,k) px per unit twist
    dd = obs[:, 2:4]
    SC = obs[:, 6] if obs.shape[1] > 6 else np.ones(n)
    perp = np.c_[-dd[:, 1], dd[:, 0]] / np.linalg.norm(dd, axis=1, keepdims=True)
    A = np.einsum("ni,nik->nk", perp, Jf)                               # d_perp . J xi = 0
    col = np.linalg.norm(Jf.reshape(-1, k), axis=0) + 1e-12             # column scaling
    best, best_in = None, np.zeros(n, bool)

    def resid(x):
        pr = Jf @ x
        return np.minimum(np.linalg.norm(dd - pr, axis=1), np.linalg.norm(dd + pr, axis=1)) / SC, pr

    for _ in range(iters):
        idx = rng.choice(n, k - 1, replace=False)
        x = np.linalg.svd(A[idx] / col)[2][-1] / col                    # direction of xi (null vector of k-1 rows)
        pr = Jf[idx] @ x
        den = np.einsum("ni,ni->", pr, pr)
        if den < 1e-12:
            continue
        x = x * np.abs(np.einsum("ni,ni->n", pr, dd[idx])).sum() / den  # scale from blur lengths
        r, _ = resid(x)
        inl = r < thr
        if inl.sum() > best_in.sum():
            best, best_in = x, inl
    if best is None or best_in.sum() < k:
        return xi, best_in
    x = best
    for _ in range(20):                                                 # sign assignment + Huber IRLS
        r, pr = resid(x)
        s = np.sign(np.einsum("ni,ni->n", pr, dd))
        s[s == 0] = 1
        wgt = np.where(r < thr, 1.0, thr / np.maximum(r, 1e-9)) * (r < 4 * thr) / SC ** 2
        Aw = (Jf * (s * np.sqrt(wgt))[:, None, None]).reshape(-1, k)
        bw = (dd * np.sqrt(wgt)[:, None]).reshape(-1)
        x = np.linalg.lstsq(Aw / col, bw, rcond=None)[0] / col
    r, _ = resid(x)
    xi[cols] = x
    return xi, r < thr


def errs(est, gt):
    """(|dv| mm/s, |dw| deg/s) after the best global sign (the sign is unobservable from one frame)."""
    e = min((est - gt, -est - gt), key=lambda q: np.linalg.norm(q[:3]) / V_MAG + np.linalg.norm(q[3:]) / W_MAG)
    return 1e3 * np.linalg.norm(e[:3]), np.rad2deg(np.linalg.norm(e[3:]))
