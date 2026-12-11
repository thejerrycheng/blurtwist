# Data

Everything the experiments read is in this folder (about 140 MB), so nothing needs to be downloaded. The real data
were recorded on 30 Nov 2026 with a Sony a7R III (FE 16-35 mm at 16 mm) mounted on a Franka FR3 robot arm, using
the scripts in `robot/`.

## Where everything is

```
data/
├── real/                                  REAL ROBOT
│   ├── captures/
│   │   ├── 20261130/                      the photos: 188 blurred / sharp photos (1280 x 854 JPEG) + one .json each
│   │   │                                  (camera settings and the robot state when the shutter fired)
│   │   ├── blur/                          one .json per trial: twist, shutter, trigger time, 100 Hz joint log
│   │   │   ├── calib.json                   calibration: focal length, scene distance, shutter lag
│   │   │   ├── all_motion/                  ★ the benchmark: 138 trials (12 motions x 5 shutters + extras)
│   │   │   ├── merged_sweep/                shutter sweep used for deblurring and the timing check
│   │   │   ├── 20261130_150219/             long exposures (1/4 s, 1/2 s)
│   │   │   ├── 20261130_151206/             aperture ladder (f/2.8 ... f/22)
│   │   │   ├── 20261130_150612/, _155603/   low-light bursts A and B
│   │   │   └── 20261130_145927/             mixed moves (the example photo of Figs. 2-3)
│   │   └── show/                          bokeh orbits (circle, heart, star) and speed ramps
│   ├── depth_pair.npy                     scene depth from the robot's own stereo pair (854 x 1280, metres)
│   ├── depth_pair_trusted.npy             the same before hole filling (NaN = not trusted)
│   ├── depth_pair.json, depth_pair_centre.png   its statistics and the centre photo
│   ├── iaai.json                          baseline output: Image as an IMU, per photo
│   └── nafnet_roi/                        baseline output: NAFNet deblurring, cropped to the evaluated region
├── assets/
│   ├── franka_fr3/                        robot model for the simulation (MuJoCo Menagerie, Apache-2.0)
│   ├── fr3_urdf/                          robot joints for the real arm's kinematics
│   └── photos/                            photo of the rig and CAD render of the camera mount (Fig. 5)
├── results/                               the paper's intermediate results (JSON), used when a step was not re-run
└── reference_numbers/                     the paper's numbers and tables (LaTeX), compared by scripts/compare_numbers.py
```

## How a trial is stored

Each file `captures/blur/<session>/<tag>.json` is one photo taken during one robot move.
- **Tag:** `<motion>_<shutter>_r<repeat>`, e.g. `pan_1-8_r0` is a pan at 1/8 s. A prefix `r_` means the move was
  reversed. `_x05_` / `_x2_` mean half / double speed.
- **Main fields:**
  - `twist`: the motion's name;
  - `tau`: exposure time (s);
  - `t_fire`: time the shutter was requested;
  - `photo`: the photo's file name;
  - `log_hi`: the 100 Hz joint log (`t`, `q`, `dq`).
- **Session settings:** `session.json` in the same folder gives the flange-to-camera transform `F_T_CAM`.

The true camera velocity is the robot's velocity over the exposure window, `[t_fire + lag, t_fire + lag + tau]`. It is
computed from the joint log in `blurtwist/real.py`.

## Not included

* **Full-resolution photos** (7952 x 5304, about 0.6 GB). Only two parts need them:
  - `experiments/real_burst.py` (Table 1c, Fig. 11);
  - the light-trace sizes in `experiments/real_design.py`.

  Without them, both scripts say so and the tables use the shipped results in `results/`. The photos are available
  from the author on request. Put them in `data/real/originals/20261130/`, or set `BLURTWIST_ORIGINALS`.
* **Baseline model weights** (NAFNet, Image as an IMU): see `baselines/README.md`. Their outputs are already included
  above.
