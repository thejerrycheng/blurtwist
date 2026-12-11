"""Franka FR3 kinematics from the URDF (data/assets/fr3_urdf): forward kinematics, geometric Jacobian, damped IK.

Poses are 4x4 numpy arrays in the robot base frame (fr3_link0). The tool frame is flange (fr3_link8) * F_T_EE; for the
camera, F_T_EE is the flange-to-camera transform each capture session records (session.json "F_T_CAM": 90 deg about
the flange z axis and 62 mm along it). The same module runs on the robot host (robot/) and in the analysis.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from blurtwist.config import FR3_URDF as URDF


def rpy_xyz(rpy, xyz) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = xyz
    return T


def rot_z(a: float) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


@dataclass
class Joint:
    name: str
    origin: np.ndarray
    revolute: bool
    lower: float = 0.0
    upper: float = 0.0
    velocity: float = 0.0


class Arm:
    """Serial chain fr3_link0 -> fr3_link8 (7 revolute joints + flange)."""

    def __init__(self, urdf: Path = URDF, tip: str = "fr3_link8"):
        joints = {}
        for j in ET.parse(urdf).getroot().iter("joint"):
            o = j.find("origin")
            T = rpy_xyz([float(v) for v in o.get("rpy", "0 0 0").split()],
                        [float(v) for v in o.get("xyz", "0 0 0").split()])
            lim = j.find("limit")
            jt = Joint(j.get("name"), T, j.get("type") == "revolute")
            if lim is not None:
                jt.lower, jt.upper, jt.velocity = (float(lim.get(k)) for k in ("lower", "upper", "velocity"))
            joints[j.find("child").get("link")] = (j.find("parent").get("link"), jt)
        chain, link = [], tip
        while link in joints:
            parent, jt = joints[link]
            chain.append(jt)
            link = parent
        self.chain = chain[::-1]
        rev = [j for j in self.chain if j.revolute]
        assert len(rev) == 7, f"expected 7 revolute joints, got {len(rev)}"
        self.q_min = np.array([j.lower for j in rev])
        self.q_max = np.array([j.upper for j in rev])
        self.dq_max = np.array([j.velocity for j in rev])
        self.F_T_EE = np.eye(4)

    def set_tool(self, F_T_EE_colmajor) -> None:
        """Tool transform from Desk (16 values, column-major)."""
        self.F_T_EE = np.asarray(F_T_EE_colmajor, float).reshape(4, 4).T

    def frames(self, q) -> list:
        """Joint frames after each revolute rotation, then the flange: 8 transforms."""
        T, out, i = np.eye(4), [], 0
        for j in self.chain:
            T = T @ j.origin
            if j.revolute:
                T = T @ rot_z(q[i])
                i += 1
            out.append(T)
        return out

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1] @ self.F_T_EE

    def jacobian(self, q) -> tuple:
        """Geometric Jacobian (6x7, [v; w]) of the tool frame and the tool pose."""
        frames = self.frames(q)
        T = frames[-1] @ self.F_T_EE
        J = np.zeros((6, 7))
        for i, F in enumerate(f for f, j in zip(frames, self.chain) if j.revolute):
            z, p = F[:3, 2], F[:3, 3]
            J[:3, i] = np.cross(z, T[:3, 3] - p)
            J[3:, i] = z
        return J, T

    def ik(self, T_goal, q0, q_rest=None, iters=200, tol_p=1e-4, tol_r=1e-3, margin=0.05):
        """Damped least-squares IK with null-space pull toward q_rest.

        Returns (q, ok). Joints are kept `margin` rad inside the hard limits.
        """
        q = np.array(q0, float)
        q_rest = q.copy() if q_rest is None else np.asarray(q_rest, float)
        lo, hi = self.q_min + margin, self.q_max - margin
        for _ in range(iters):
            J, T = self.jacobian(q)
            e = np.r_[T_goal[:3, 3] - T[:3, 3], rot_err(T_goal[:3, :3], T[:3, :3])]
            if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_r:
                return q, bool(np.all((q >= lo) & (q <= hi)))
            lam = 1e-2
            Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.1 * (q_rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return q, False

    def ik_goal(self, T_goal, q0, margin=0.05, tries: int = 10):
        """Robust IK for a single target pose: the joint solution nearest q0, or (q0, False) when out of reach.

        Each attempt is damped least squares with (a) joints that sit on a limit and are pushed outward taken out of
        the solve, instead of being clipped (clipping is what made the old solver stall at a limit), and (b) a
        null-space pull toward a rest posture. Attempts: from q0; from q0 pulled toward the middle of the joint
        ranges; then from perturbed starts (fixed seed: the same target always gives the same answer)."""
        q0 = np.asarray(q0, float)
        lo, hi = self.q_min + margin, self.q_max - margin
        mid = 0.5 * (lo + hi)

        def solve(q, rest, iters=120):
            q = np.clip(q, lo, hi)
            for _ in range(iters):
                J, T = self.jacobian(q)
                e = np.r_[T_goal[:3, 3] - T[:3, 3], rot_err(T_goal[:3, :3], T[:3, :3])]
                ne = float(np.linalg.norm(e))
                if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                    return q, True
                if ne > 0.25:                                # far away: a bounded step along the error
                    e = e * (0.25 / ne)
                free = np.ones(7, bool)
                for _ in range(3):
                    Jf = J * free
                    lam2 = 4e-4 + 0.02 * min(ne, 0.5) ** 2
                    Jp = Jf.T @ np.linalg.inv(Jf @ Jf.T + lam2 * np.eye(6))
                    # exact null-space projector: the damped inverse would leak the posture pull into the tool error
                    dq = Jp @ e + (np.eye(7) - np.linalg.pinv(Jf, rcond=1e-3) @ Jf) @ (free * 0.15 * (rest - q))
                    dq = np.clip(dq, -0.25, 0.25)
                    out = ((q + dq < lo - 1e-9) | (q + dq > hi + 1e-9)) & free
                    if not out.any():
                        break
                    free &= ~out
                q = np.clip(q + dq, lo, hi)
            return q, False

        best, rng = None, np.random.default_rng(7)
        starts = [(q0, q0), (q0, 0.5 * (q0 + mid))] + [(q0 + rng.uniform(-0.6, 0.6, 7), q0) for _ in range(max(0, tries - 2))]
        for k, (seed, rest) in enumerate(starts):
            q, ok = solve(seed, rest)
            if ok:
                d = float(np.max(np.abs(q - q0)))
                if best is None or d < best[0]:
                    best = (d, q)
                if k < 2 or best[0] < 1.0:                   # the direct answers are the nearest ones: stop looking
                    break
        return (best[1], True) if best else (q0, False)


def rot_err(R_goal, R) -> np.ndarray:
    """Axis-angle error (world frame) taking R to R_goal."""
    Re = R_goal @ R.T
    a = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1.0, 1.0))
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    if np.pi - a < 1e-6:  # 180 deg: axis from the symmetric part
        w, V = np.linalg.eigh((Re + np.eye(3)) / 2)
        return V[:, -1] * a
    return v * a / (2 * np.sin(a))
