#!/usr/bin/env bash
# Smoke test on the shipped data (about 3 min): the real-robot benchmark end to end (138 photos), its statistics, the
# component scatter, the orbit analysis and the benchmark table, plus one simulated frame (checks MuJoCo rendering).
# Prints the headline numbers and diffs the regenerated macro files against the paper's.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
[ -x .venv/bin/python ] && PY=.venv/bin/python
[ "$(uname)" = Linux ] && export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MPLBACKEND=Agg PYTHONWARNINGS=ignore
q() { echo "== $*"; "$PY" "$@" > /dev/null; }

q experiments/real_benchmark.py all_motion
q experiments/real_benchmark.py all_motion --plane --name mb_real_blur_plane
q experiments/real_stats.py
q experiments/real_gt_scatter.py
q experiments/real_plan_baseline.py
q experiments/real_settings.py
q experiments/real_orbit.py
q experiments/real_tables.py
echo "== one simulated frame"
"$PY" - <<'PY'
import sys; sys.path.insert(0, ".")
import numpy as np, mujoco
from blurtwist import sim, twist as T
r = mujoco.Renderer(sim.m, T.H, T.W); rd = mujoco.Renderer(sim.m, T.H, T.W); rd.enable_depth_rendering()
Z = sim.depth_map(rd); WT = T.texture_weight(sim.sharp(r, np.zeros(6), 0.0)); xi = sim.twists()[0]; tau = 1 / 30
img, K = sim.blurred(r, xi, tau, 40, np.random.default_rng(0))
obs = T.local_blurs(img, Z, wt=WT); est, inl = T.solve_twist(obs, tau, list(range(6)), np.random.default_rng(1))
ev, ew = T.errs(est, xi)
print(f"   simulated 1/30 s frame ({K} renders): {len(obs)} patches, {inl.sum()} inliers, error {ew:.2f} deg/s, {ev:.0f} mm/s "
      f"(true speeds 15 deg/s, 150 mm/s)")
PY
echo
echo "== headline numbers (real robot, frames with 5-35 px of blur)"
"$PY" - <<'PY'
import re, sys; sys.path.insert(0, ".")
from blurtwist import config
m = {}
for f in ("mb_real_numbers", "mb_gt_numbers", "mb_orbit_numbers"):
    m.update(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (config.NUM / f"{f}.tex").read_text()))
print(f"   frames: {m['RsN']} photos, {m['RsNin']} in range")
print(f"   BlurTwist (stereo depth): angular {m['RsEw']} deg/s [95% CI {m['RsEwLo']}, {m['RsEwHi']}], linear {m['RsEv']} mm/s, direction {m['RsDir']} deg")
print(f"   BlurTwist (one plane)   : angular {m['RsPlEw']} deg/s, linear {m['RsPlEv']} mm/s")
print(f"   rotation-only fit       : angular {m['RsEwRot']} deg/s")
print(f"   Image as an IMU         : angular {m['IaEw']} deg/s, linear {m['IaEv']} mm/s; ours better on {m['IaBetter']}/{m['IaN']} frames")
print(f"   per-component slope (rotation) {m['GtSlopeRotMin']}-{m['GtSlopeRotMax']}, R^2 {m['GtRtwoRotMin']}-{m['GtRtwoRotMax']}")
print(f"   bokeh orbits: tracking RMS {m['OrTrackRmsLo']}-{m['OrTrackRmsHi']} mm, lap covered {m['OrLapLo']}-{m['OrLapHi']}%")
PY
echo
echo "== regenerated macros against the paper"
"$PY" scripts/compare_numbers.py
