# Capture tools (need the hardware)

These scripts recorded every real photo and robot log in `data/real/captures`. They run on the robot PC next to the
robot control stack (a Franka FR3 web server with planner, collision filter and deadman, reached over HTTPS/WebSocket,
and the arm node's 100 Hz ZMQ telemetry); that stack is not part of this release. Set `FRANKA_CTL` to its checkout
(it provides `config/robots.yaml`, `config/secrets.yaml` and the `captures/` folder). Nothing here is needed to
reproduce the paper's results from the shipped data.

| Script | What it records | Output |
|---|---|---|
| `blur_calib.py static` | 5 sharp photos at rest: centre, pan +-3 deg, truck +-20 mm (focal length, image axes, the stereo pair for `real_depth_pair.py`) | `captures/blur/calib.json` |
| `blur_calib.py lag` | 5 pans at 1/250 s: shutter lag between the trigger request and the exposure | `calib.json` (`lead_s`) |
| `blur_capture.py` | one smooth rest-to-rest move per (twist, shutter, repeat) with the shutter fired at peak speed; 12 twists (6 pure, 6 mixed), 15 deg/s and 150 mm/s at nominal speed; also `--apertures` (aperture ladder) and `--burst N` (jittered short frames + a clean reference) | `captures/blur/<session>/<tag>.json` + photos in `captures/<day>/` |
| `show_moves.py orbit` / `ramp` | designed motion during a long exposure: the lens centre on a circle / heart / star around a pivot (synthetic aperture), or a pan travelled at constant speed vs from rest | `captures/show/<session>/` |
| `state_log.py` | background subscriber to the arm node's 100 Hz joint telemetry (`log_hi` in each trial record) | (library) |

Hardware: Franka FR3 with a 3D-printed bracket (see `data/assets/photos/mount_exploded_labeled.png`), Sony a7R III with an FE 16-35 mm F2.8 GM II at
16 mm, tethered over USB (gphoto2) through the control stack. Camera frame: x image right, y image down, z along the
lens; origin at the sensor, 62 mm out of the flange (`F_T_CAM` in each `session.json`). Kinematics:
`blurtwist/kinematics.py` (shared with the analysis). Extra Python packages on the robot PC: `requests`, `websockets`,
`pyyaml`, `pyzmq`, `msgpack`, `urllib3`.

Typical session (dry runs plan only and move nothing):

```bash
export FRANKA_CTL=/path/to/control/stack
python robot/blur_calib.py static --dry --claim     # check the poses
python robot/blur_calib.py static && python robot/blur_calib.py lag
python robot/blur_capture.py --robot NAME --dry
python robot/blur_capture.py --robot NAME          # the full set
```

Stop at any time with Ctrl-C, the GUI's STOP, `touch ~/STOP_BLUR`, or the E-stop.
