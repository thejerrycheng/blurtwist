"""Rendering of motion-blurred frames in the simulated scene (blurtwist/scene.py, MuJoCo).

A blurred frame is the mean of K sharp linear-radiance renders along the screw motion T(t) = T0 exp(xi t),
t in [-tau/2, tau/2], plus Poisson-Gaussian sensor noise. Depth is rendered at mid-exposure; it stands in for the
robot's static scan of the scene. Importing this module builds the scene once (model `m`, data `d`).
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

from blurtwist import scene as S
from blurtwist import twist as T

R0 = np.c_[S.RIGHT, -S.UPV, S.D]          # world-from-camera, OpenCV axes (x right, y down, z forward)

m, d, info = S.build()
CAM = info["cam"]
OPT = mujoco.MjvOption()
OPT.geomgroup[:] = [1, 0, 1, 0, 0, 0]     # set + robot visuals; the camera rig and markers are hidden


def set_cam(xi, t):
    """Move the "lens" camera to the pose exp(xi t) relative to the rest pose."""
    R, p = T.exp_twist(xi, t)
    Rw = R0 @ R
    m.cam_pos[CAM] = S.LENS + R0 @ p
    Rmj = np.c_[Rw[:, 0], -Rw[:, 1], -Rw[:, 2]]          # MuJoCo camera: x right, y up, looks along -z
    q = Rotation.from_matrix(Rmj).as_quat()               # x y z w
    m.cam_quat[CAM] = [q[3], q[0], q[1], q[2]]
    mujoco.mj_forward(m, d)


def sharp(r, xi, t):
    """Sharp linear-radiance render (display JPEG ** 2.2) at time t of the motion."""
    set_cam(xi, t)
    r.update_scene(d, camera=CAM, scene_option=OPT)
    return (r.render() / 255.0) ** 2.2


def depth_map(rd):
    """Metric depth at the rest pose (renderer with depth rendering enabled)."""
    set_cam(np.zeros(6), 0.0)
    rd.update_scene(d, camera=CAM, scene_option=OPT)
    return rd.render().astype(np.float64)


def blurred(r, xi, tau, kmax, rng):
    """Mean of K sub-exposure renders (K ~ 2 samples per pixel of the longest blur) + sensor noise."""
    K = int(np.clip(2 * np.ceil(kmax) + 1, 5, 301))
    acc = 0
    for t in np.linspace(-tau / 2, tau / 2, K):
        acc = acc + sharp(r, xi, t)
    x = acc / K
    e = rng.poisson(np.clip(x, 0, None) * T.PHOTONS) + rng.normal(0, T.READ, x.shape)
    return e / T.PHOTONS, K


def flow_check(r, Z, xi, tau):
    """Convention check: model flow tau*J*xi vs exact reprojection of the depth map through exp(xi tau)."""
    H, W, F, CX, CY = T.H, T.W, T.F, T.CX, T.CY
    ys, xs = np.mgrid[20:H - 20:40, 20:W - 20:40]
    z = Z[ys, xs].ravel()
    x, y = xs.ravel() - CX, ys.ravel() - CY
    X = np.c_[x * z / F, y * z / F, z]
    Ra, pa = T.exp_twist(xi, -tau / 2)
    Rb, pb = T.exp_twist(xi, tau / 2)
    Xa, Xb = (X - pa) @ Ra, (X - pb) @ Rb
    exact = F * (Xb[:, :2] / Xb[:, 2:] - Xa[:, :2] / Xa[:, 2:])
    model = tau * T.jac(x, y, z) @ xi
    return float(np.median(np.linalg.norm(model - exact, axis=1))), float(np.median(np.linalg.norm(exact, axis=1)))


def twists(seed=T.SEED, n=T.N_TWIST):
    """The study's random twists: |v| = V_MAG, |w| = W_MAG, directions uniform on the sphere (seeded)."""
    rng = np.random.default_rng(seed)
    unit = lambda a: a / np.linalg.norm(a)  # noqa: E731
    return [np.r_[T.V_MAG * unit(rng.normal(size=3)), T.W_MAG * unit(rng.normal(size=3))] for _ in range(n)]
