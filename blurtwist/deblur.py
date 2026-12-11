"""Non-blind deblurring with the blur the robot executed, and the helpers it shares with the timing check.

  1. Camera poses over the exposure: joint states (~100 Hz) interpolated at K instants t_k over
     [t_req + lag + delta, + tau]; T_k = FK(q(t_k)) moved to the entrance pupil.
  2. Per-pixel displacements: a pixel x of the mid-exposure image with depth Z(x) back-projects to X; at t_k it
     projects to q_k(x) = pi(T_k^-1 T_mid X), D_k(x) = q_k(x) - x.
  3. Blur operator: (H L)(x) = 1/K sum_k L(x - D_k(x)); adjoint (H^T y)(x) ~ 1/K sum_k y(x + D_k(x)) (smooth fields).
  4. Richardson-Lucy with total-variation regularisation (Dey et al. 2006):
     L <- L * H^T(B / H L) / (1 - lambda div(grad L / |grad L|)).
The constant-twist ("box") model of the paper is the special case D_k = s_k tau J(x, Z) xi, s_k uniform in [-1/2, 1/2].
"""
import cv2
import numpy as np

from blurtwist import imaging as RS
from blurtwist import twist as P
from blurtwist.real import WW


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def load(path):
    """Photo at the working width in linear sRGB (the exact sRGB curve, used by the deblurring experiments)."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im.shape[1] != WW:
        im = cv2.resize(im, (WW, round(im.shape[0] * WW / im.shape[1])), interpolation=cv2.INTER_AREA)
    return srgb_to_lin(im[:, :, ::-1].astype(np.float64) / 255.0)


def register(ref, img):
    """The reference warped onto `img` by an ECC homography on the display luminance (identity if ECC fails)."""
    g = lambda x: cv2.GaussianBlur(RS.tm(x).mean(-1).astype(np.float32), (0, 0), 1.5)  # noqa: E731
    Wm = np.eye(3, dtype=np.float32)
    try:
        _, Wm = cv2.findTransformECC(g(img), g(ref), Wm, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return ref
    h, w = img.shape[:2]
    return cv2.warpPerspective(ref.astype(np.float32), Wm, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).astype(np.float64)


def gmsd(a, b):
    """Gradient magnitude similarity deviation (Xue et al. 2014), display luminance; lower is better."""
    def gm(x):
        x = RS.tm(x).mean(-1).astype(np.float32)
        return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3))
    ga, gb = gm(a), gm(b); c = 0.0026
    return float(np.std((2 * ga * gb + c) / (ga ** 2 + gb ** 2 + c)))


def joint_log(rec):
    """Time stamps and joint angles of a trial (the 100 Hz telemetry log when present, else the slower one)."""
    hi = [dict(r, q=r.get("q") or r.get("q_cmd")) for r in rec.get("log_hi") or []]
    rows = [r for r in hi if r["q"] is not None]
    if len(rows) < 10:
        rows = [r for r in rec.get("log") or [] if r.get("q") is not None]
    t = np.array([r["t"] for r in rows]); q = np.array([r["q"] for r in rows])
    o = np.argsort(t)
    return t[o], q[o]


def poses(arm, t, q, ts, pupil):
    """Camera (entrance pupil) poses at the times ts, from the joint log (t, q)."""
    off = np.eye(4); off[2, 3] = pupil
    return [arm.fk(np.array([np.interp(s, t, q[:, j]) for j in range(7)])) @ off for s in ts]


def displacements(Ts, Z, f, cx, cy, win):
    """D_k(x) for the pixels of `win` (slices) from the mid-exposure pose (middle of Ts)."""
    ys, xs = np.mgrid[win[0], win[1]].astype(np.float64)
    z = Z[win]
    X = np.stack([(xs - cx) * z / f, (ys - cy) * z / f, z], -1)
    Tm = Ts[len(Ts) // 2]
    out = []
    for Tk in Ts:
        M = np.linalg.inv(Tk) @ Tm
        Xk = X @ M[:3, :3].T + M[:3, 3]
        out.append((f * Xk[..., 0] / Xk[..., 2] + cx - xs, f * Xk[..., 1] / Xk[..., 2] + cy - ys))
    return out


def H(L, D, xx, yy, sign=-1.0):
    """Blur operator (sign -1) or its adjoint (sign +1) for the displacement fields D."""
    acc = 0
    for dx, dy in D:
        acc = acc + RS.warp(L, xx + sign * dx, yy + sign * dy)
    return acc / len(D)


def rl_tv(B, D, iters=60, lam=0.002):
    """Richardson-Lucy deconvolution with total-variation regularisation (Dey et al. 2006)."""
    h, w = B.shape[:2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    B = np.clip(B, 1e-4, None)
    L = B.copy()
    for _ in range(iters):
        ratio = B / np.clip(H(L, D, xx, yy, -1.0), 1e-4, None)
        corr = H(ratio, D, xx, yy, +1.0)
        if lam > 0:
            gy, gx = np.gradient(L, axis=(0, 1))
            n = np.sqrt(gx ** 2 + gy ** 2) + 1e-3
            div = np.gradient(gx / n, axis=1) + np.gradient(gy / n, axis=0)
            L = L * corr / np.clip(1 - lam * div, 0.2, None)
        else:
            L = L * corr
        L = np.clip(L, 0, 1.5)
    return L


def measured_blur(B, Z, tau, roi):
    """Cepstral blur vectors (unsigned) of the patches whose centre lies in the region: list of (x, y, dx, dy) in full-frame px."""
    obs = P.local_blurs(B, Z, 6.0, None)
    y0, x0, h, w = roi
    out = []
    for o in obs:
        x, y = o[0] + P.CX, o[1] + P.CY
        if x0 <= x < x0 + w and y0 <= y < y0 + h:
            out.append((x, y, o[2], o[3]))
    return np.array(out)
