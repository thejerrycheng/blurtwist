"""BlurTwist on real photographs (Sony a7R III on a Franka FR3): loading, camera model and ground truth.

Stand-ins for what the simulator knew exactly:
  intrinsics   f_px = focal length (calibration) / 35.9 mm sensor width x 1280 px working width; principal point at
               the image centre; no distortion model;
  depth        the robot's stereo depth map (experiments/real_depth_pair.py), or one fronto-parallel plane;
  truth        camera-frame twist from the joint log, xi = Ad^-1 J(q) dq (FR3 kinematics, blurtwist/kinematics.py),
               averaged over the exposure window [t_request + lead, + tau] and moved to the entrance pupil
               (v_p = v + w x r, r = pupil offset along the lens axis).
"""
import cv2
import numpy as np

from blurtwist import twist as P

WW, SENSOR_MM = 1280, 35.9                 # working width (px), full-frame sensor width (mm)
MODELS = {"full": (list(range(6)), False), "rot": ([3, 4, 5], False)}     # 6-DoF fit, rotation-only fit
LO, HI = 5, 35           # px: below, the cepstrum peak sits inside its own main lobe; above, it leaves the patch pyramid


def load_linear(path) -> np.ndarray:
    """Photo resized to the working width, in (approximately) linear light: (JPEG / 255) ** 2.2."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    im = cv2.resize(im, (WW, round(im.shape[0] * WW / im.shape[1])), interpolation=cv2.INTER_AREA)
    return (im[:, :, ::-1].astype(np.float64) / 255.0) ** 2.2


def set_camera(h: int, f_px: float) -> None:
    """Set the estimator's image geometry (blurtwist.twist) for a WW x h photo with focal length f_px."""
    P.W, P.H, P.F = WW, h, f_px
    P.CX, P.CY = (WW - 1) / 2, (h - 1) / 2


def estimate(img: np.ndarray, tau: float, z) -> dict:
    """Twist from one blurred photo: blur vectors on a 3-level pyramid, then the 6-DoF and rotation-only fits.
    z: per-pixel depth map (H x WW, m) or one plane distance."""
    Z = np.full(img.shape[:2], z) if np.isscalar(z) else z
    obs = P.local_blurs_ms(img, Z)
    out = {"n_patch": len(obs), "obs": obs}
    for name, (cols, _) in MODELS.items():
        est, inl = P.solve_twist(obs, tau, cols, np.random.default_rng(P.SEED + 1)) if len(obs) else (np.zeros(6), np.zeros(0, bool))
        out[name] = {"est": est, "inl": inl}
    return out


def direction_err(est, gt) -> float:
    """Angle (deg) between estimated and true twist, each part scaled by its nominal speed; sign-free. A timing error
    of the exposure window changes the twist's size but not its direction on a screw path."""
    s = np.r_[np.ones(3) / P.V_MAG, np.ones(3) / P.W_MAG]
    a, b = est * s, gt * s
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return float("nan")
    return float(np.rad2deg(np.arccos(np.clip(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b), 0, 1))))


def log_twist(arm, rec: dict, t0: float, tau: float, pupil_z: float):
    """Mean camera-frame twist over [t0, t0 + tau] from the trial's joint log, and the log rate. None if not covered."""
    hi = [dict(r, q=r.get("q") or r.get("q_cmd")) for r in rec.get("log_hi") or []]
    rows = [r for r in hi if r["q"] is not None and r.get("dq") is not None]
    if len(rows) < 10:
        rows = [r for r in rec.get("log") or [] if r.get("q") is not None and r.get("dq") is not None]
    if len(rows) < 3:
        return None, 0.0
    t = np.array([r["t"] for r in rows]); q = np.array([r["q"] for r in rows]); dq = np.array([r["dq"] for r in rows])
    if not (t[0] <= t0 and t0 + tau <= t[-1]):
        return None, float((len(t) - 1) / (t[-1] - t[0]))
    xs = []
    for ts in np.linspace(t0, t0 + tau, 9):
        qi = np.array([np.interp(ts, t, q[:, j]) for j in range(7)]); dqi = np.array([np.interp(ts, t, dq[:, j]) for j in range(7)])
        J, T = arm.jacobian(qi)
        x = J @ dqi; R = T[:3, :3]
        v, w = R.T @ x[:3], R.T @ x[3:]
        xs.append(np.r_[v + np.cross(w, [0, 0, pupil_z]), w])
    return np.mean(xs, 0), float((len(t) - 1) / (t[-1] - t[0]))
