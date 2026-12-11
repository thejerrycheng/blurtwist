"""Paper Table "Ways to know the camera's velocity" (mb_compare_numbers.tex): reference baselines on the real benchmark.

On the same in-range frames (5-35 px predicted blur) as the headline result, this scores two references that need no
image at all against the robot's logged twist (the ground truth of blurtwist/real.py):
  zero     report no motion: e = |true twist|, the error floor any estimate must beat;
  command  the twist the robot planner commanded for the trial (xi_cmd in the trial JSON, the peak of the rest-to-rest
           screw motion, in the camera frame), moved to the entrance pupil like the ground truth (v_p = v + w x r).
           It needs the robot's plan, which a camera on its own does not have.
and reads, from the benchmark result, the rotation-only fit's translation error (it estimates no translation, so its
e_v is |v_true|) for the comparison table. Each method's other errors come from experiments/real_stats.py.

    python experiments/real_plan_baseline.py
Input: mb_real_blur.json (experiments/real_benchmark.py), the trial JSONs in data/real/captures/blur.
Output: outputs/numbers/mb_compare_numbers.tex
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402

LO, HI = 5, 35


def main() -> None:
    d = json.load(open(config.result("mb_real_blur.json")))
    r = np.array([0.0, 0.0, d["pupil_z_m"]])
    cmd = {}
    for f in glob.glob(str(config.CAPTURES / "blur" / "**" / "*.json"), recursive=True):
        j = json.load(open(f))
        if isinstance(j, dict) and "xi_cmd" in j:
            cmd.setdefault(j["tag"], np.array(j["xi_cmd"], float))
    rows = [x for x in d["rows"] if LO <= x["blur_px"] <= HI]
    ew0, ev0, ewc, evc, ewo, rot_ev = [], [], [], [], [], []
    for x in rows:
        g = np.array(x["gt"])
        c = cmd[x["tag"]]
        vc = c[:3] + np.cross(c[3:], r)
        ew0.append(np.degrees(np.linalg.norm(g[3:]))); ev0.append(1e3 * np.linalg.norm(g[:3]))
        ewc.append(np.degrees(np.linalg.norm(c[3:] - g[3:]))); evc.append(1e3 * np.linalg.norm(vc - g[:3]))
        ewo.append(x["full"]["ew"]); rot_ev.append(x["rot"]["ev"])
    ewc, ewo = np.array(ewc), np.array(ewo)
    m = {"CmpN": len(rows),
         "CmpZeroEw": f"{np.median(ew0):.1f}", "CmpZeroEv": f"{np.median(ev0):.0f}",
         "CmpCmdEw": f"{np.median(ewc):.2f}", "CmpCmdEv": f"{np.median(evc):.1f}",
         "CmpRotEv": f"{np.median(rot_ev):.0f}",
         "CmpOursVsCmd": int((ewo < ewc).sum())}
    config.NUM.mkdir(parents=True, exist_ok=True)
    config.write_macros(config.NUM / "mb_compare_numbers.tex", m, "experiments/real_plan_baseline.py")
    print(f"{len(rows)} frames | zero: {m['CmpZeroEw']} deg/s, {m['CmpZeroEv']} mm/s | robot command: {m['CmpCmdEw']} deg/s, "
          f"{m['CmpCmdEv']} mm/s | rotation-only e_v {m['CmpRotEv']} mm/s | ours beats the command on {m['CmpOursVsCmd']}/{len(rows)}")


if __name__ == "__main__":
    main()
