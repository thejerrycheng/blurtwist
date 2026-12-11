"""BlurTwist demo: the camera's velocity from ONE motion-blurred photo, checked against the robot's joint log.

    python demo.py                                  # a 1/8 s mixed move
    python demo.py 153546_pan_1-8_r0                # any trial in data/real/captures/blur/all_motion
    python demo.py --list                           # list the trials

Prints the estimated and the true twist and saves outputs/demo.png (the photo with its measured blur per patch).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blurtwist import config, twist as P  # noqa: E402
from blurtwist.kinematics import Arm  # noqa: E402
from blurtwist.real import SENSOR_MM, WW, estimate, load_linear, log_twist, set_camera  # noqa: E402

SESSION = config.CAPTURES / "blur" / "all_motion"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trial", nargs="?", default="145927_mix5_1-8_r0", help="trial name (see --list)")
    ap.add_argument("--list", action="store_true", help="list the available trials")
    a = ap.parse_args()
    if a.list:
        print("\n".join(sorted(f.stem for f in SESSION.glob("*_r*.json")))); return 0

    # 1. the trial: photo, shutter time and robot log; the calibration; the robot's stereo depth map
    rec = json.loads((SESSION / f"{a.trial}.json").read_text())
    cal = json.loads(config.CALIB.read_text())
    depth = np.load(config.DEPTH).astype(float)
    jpg = next(x for x in rec["photo"]["files"] if x.lower().endswith(".jpg"))
    img = load_linear(config.CAPTURES / rec["photo"]["day"] / jpg)
    set_camera(img.shape[0], cal["focal_mm"] / SENSOR_MM * WW)
    tau = rec["tau"]

    # 2. BlurTwist: blur per patch (cepstrum) -> one robust linear fit for the 6-DoF twist
    r = estimate(img, tau, depth)
    est, inl = r["full"]["est"], r["full"]["inl"]

    # 3. ground truth: the camera twist from the robot's joint log over the exposure
    arm = Arm(); arm.F_T_EE = np.array(json.loads((SESSION / "session.json").read_text())["F_T_CAM"])
    gt, _ = log_twist(arm, rec, rec["t_fire"] + cal["lead_s"], tau, cal.get("pupil_z_m", 0.0))
    if est @ gt < 0:                       # one photo cannot tell forward from backward: report the better sign
        est = -est
    ev, ew = P.errs(est, gt)

    fmt = lambda x: f"v = ({', '.join(f'{1e3 * c:6.1f}' for c in x[:3])}) mm/s   w = ({', '.join(f'{np.rad2deg(c):5.1f}' for c in x[3:])}) deg/s"  # noqa: E731
    print(f"photo {jpg}  (shutter {rec['shutter']} s, {r['n_patch']} patches, {inl.sum()} inliers)")
    print(f"  BlurTwist : {fmt(est)}")
    print(f"  robot log : {fmt(gt)}")
    print(f"  error     : {ew:.2f} deg/s, {ev:.1f} mm/s")

    # 4. figure: measured blur per patch (orange: inliers, red: rejected) on the photo
    o = r["obs"]
    plt.figure(figsize=(8, 8 * img.shape[0] / WW))
    plt.imshow(P.tonemap(img, 1.0)); plt.axis("off")
    for i in range(len(o)):
        c, d = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY]), o[i, 2:4] / 2
        plt.plot(*np.c_[c - d, c + d], color="#F28E2B" if inl[i] else "#D03030", lw=1.2)
    config.OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.OUT / "demo.png", dpi=150, bbox_inches="tight", pad_inches=0)
    print(f"saved {config.OUT / 'demo.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
