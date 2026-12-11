# BlurTwist: one blurred photo is a speedometer

**Robot-grounded 6-DoF camera velocity from motion blur.** CSC2529 Computational Imaging, University of Toronto, final project.

**[Report (PDF)](docs/BlurTwist_report.pdf)** · **[Poster (PDF)](docs/BlurTwist_poster.pdf)** · **[Project page (videos)](https://thejerrycheng.github.io/blurtwist.html)**

<p align="center"><img src="docs/media/overview.jpg" width="860"></p>

A motion-blurred photo is usually thrown away. BlurTwist reads it instead: from **one** blurred photo it recovers how
fast the camera was moving and turning while the shutter was open. That is all 6 numbers of its velocity
("twist"): 3 for translation and 3 for rotation. It needs **no neural network and no training**.

<p align="center">
  <img src="docs/media/demo.jpg" width="640"><br>
  <em>One real 1/8 s photo. Each line is the blur measured in one patch (orange: used, red: rejected).<br>
  From these lines alone: 0.67 deg/s and 3.4 mm/s error against the robot's own log.</em>
</p>

---

## How it works

<p align="center"><img src="docs/media/method.jpg" width="560"></p>

1. **Measure.** In every 128 px patch, the *cepstrum* of the photo has a sharp dip at the blur streak `d`.
2. **Model.** Each streak is a linear function of the camera twist: `d = A ξ`. Here `A` depends on the shutter
   time, the pixel and the scene depth.
3. **Solve.** About 290 patches give one small robust least-squares problem (RANSAC + Huber), which returns `ξ`.

The camera rides on a robot arm (Franka FR3 + Sony a7R III), and the robot supplies what one photo lacks:
- the **scene depth**, from a 40 mm stereo pair the arm takes itself;
- the **true velocity**, from its joint log, which is used to check every estimate.

<p align="center"><img src="docs/media/hardware.jpg" width="640"><br><em>The rig and the 3D-printed camera mount.</em></p>

## Results

**Camera velocity from one photo** (138 real photos; median error over the photos with 5–35 px of blur):

| Method | Rotation error | Translation error |
|---|---|---|
| **BlurTwist (ours)** | **1.37 deg/s** | **13.2 mm/s** |
| Image as an IMU (learned, ICCV 2025) | 7.78 deg/s | 132.9 mm/s |

Compared photo by photo on the same 88 frames, ours has the lower rotation error on 86.

<p align="center"><img src="docs/media/real_gallery.jpg" width="820"><br>
<em>Per camera motion: the measured blur (left) and the 6 velocity components: robot log, ours, Image as an IMU.</em></p>

**Knowing the motion helps the photo too:**

| Deblurring (known blur) | Bokeh shapes drawn by the robot | Low-light burst merged with robot poses |
|:---:|:---:|:---:|
| <img src="docs/media/deblur.gif" width="270"> | <img src="docs/media/bokeh.gif" width="270"> | <img src="docs/media/burst.gif" width="270"> |

<p align="center"><img src="docs/media/shutter.gif" width="420"><br>
<em>Simulation: the same motion at longer shutter times gives longer streaks. BlurTwist reads streaks of 5–35 px.</em></p>

More videos and interactive results are on the [project page](https://thejerrycheng.github.io/blurtwist.html). Full
details are in the report.

---

## Quick start (5 minutes)

**Step 1: get the code.** All the data is included (about 140 MB), so there is nothing else to download.
```bash
git clone https://github.com/thejerrycheng/blurtwist.git
cd blurtwist
```

**Step 2: install** (Python 3.11; no GPU needed).
```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
<sub>No Python 3.11? Use `conda create -n blurtwist python=3.11` or `uv venv -p 3.11`.</sub>

**Step 3: try it on one photo** (2 seconds).
```bash
python demo.py
```
```
photo 150028_175_mix5_1-8_r0.jpg  (shutter 1/8 s, 291 patches, 159 inliers)
  BlurTwist : v = (  88.1,   30.0,  -80.3) mm/s   w = (-10.7,  -6.0,   1.7) deg/s
  robot log : v = (  90.0,   28.9,  -82.8) mm/s   w = (-11.4,  -5.9,   1.6) deg/s
  error     : 0.67 deg/s, 3.4 mm/s
saved outputs/demo.png
```
To try another photo, run `python demo.py --list` to see all 138, then e.g. `python demo.py 153546_pan_1-8_r0`.

**Step 4: reproduce the paper's main result** (about 3 minutes).
```bash
bash scripts/quick_test.sh
```
This re-runs the benchmark on all 138 photos, prints the headline numbers and checks them against the paper. Each
number file should print `MATCH`.

## Reproduce everything (about 1.2 hours)

```bash
bash scripts/run_all.sh            # all figures, tables and numbers, then compares them with the paper
bash scripts/run_all.sh real       # only the real-robot part (~25 min)
bash scripts/run_all.sh sim        # only the simulation part (~45 min)
```

Results are written to `outputs/`:

| Folder | What is in it |
|---|---|
| `outputs/figures/` | every figure of the report |
| `outputs/numbers/` | every table and number of the report (LaTeX) |
| `outputs/results/` | raw results (JSON) |

A run ends with `scripts/compare_numbers.py`, which prints `MATCH` / `DIFF` for every number file. On a clean
checkout, every real-robot file matches the paper exactly. Simulation numbers can differ slightly between machines,
because MuJoCo renders through the local graphics driver.

Every script also runs on its own, e.g. `python experiments/real_benchmark.py all_motion`. Add `--help` to see its
options.

### Which script makes which figure / table

All scripts are in `experiments/`. An arrow means "run the first script, then the second".

| Report | Shows | Script | Output (`outputs/`) |
|---|---|---|---|
| Fig. 1, 2 | overview, method in three steps (drawn around real images) | `fig_hero.py` (needs LuaLaTeX) | `figures/mb_hero.pdf`, `mb_technique.pdf` |
| Fig. 3 | the method on one real photo | `real_examples.py` → `real_method_figures.py` | `figures/mb_real_principle.pdf` |
| Fig. 4 | robot depth + timing check | `real_depth_pair.py`, `real_sync.py` → `real_measure_figure.py` | `figures/mb_measure.pdf` |
| Fig. 5 | hardware | `report_grids.py` | `figures/setup/` |
| Fig. 6 | simulation | `sim_pilot.py` → `sim_report_figures.py` | `figures/mb_pilot.pdf` |
| Fig. 7 | velocity per camera motion | `real_gallery.py` | `figures/mb_real_gallery.pdf` |
| Fig. 8 | real error vs. blur / shutter | `real_benchmark.py` → `real_stats.py` | `figures/mb_real_twist.pdf` |
| Fig. 9 | estimate vs. robot, per component | `real_gt_scatter.py` | `figures/mb_real_gt_scatter.pdf` |
| Fig. 10 | deblurring, 6 photos × 5 methods | `real_deblur.py` → `report_grids.py` | `figures/deblur/`, `numbers/mb_deblur_grid.tex` |
| Fig. 11 | low-light burst | `real_burst.py` (needs full-res photos) | `figures/mb_real_burst_native.pdf` |
| Fig. 12 | robot as an aperture (bokeh) | `report_grids.py`, `real_design.py` | `figures/bokeh/` |
| Fig. 13 | why the bokeh comes out round | `real_orbit.py` | `figures/mb_real_orbit.pdf` |
| Table 1 | real benchmark | `real_benchmark.py`, `real_stats.py`, `real_deblur.py` → `real_tables.py` | `numbers/mb_real_bench.tex` |
| Table 2 | simulation: what known motion buys | `sim_cinema.py`, `sim_design.py` | `numbers/mb_cinema_numbers.tex`, `mb_design_numbers.tex` |
| Table 3 | simulation ablations | `sim_pilot.py`, `sim_validate.py`, `sim_aperture.py` | `numbers/mb_numbers.tex`, `mb_validate_numbers.tex`, `mb_aperture_numbers.tex` |
| Table 4 | real error by condition | `real_stats.py` → `real_method_figures.py` | `numbers/mb_real_breakdown.tex` |
| Table 5 | baselines | `real_plan_baseline.py` | `numbers/mb_compare_numbers.tex` |
| Table 6 | camera settings | `real_settings.py` | `numbers/mb_settings_numbers.tex` |

Some scripts need another script's output. If that output is missing, they use the paper's copy in `data/results/`
and print a message saying so.

## Where things are

```
blurtwist/
├── demo.py                 ← start here: velocity from one photo
├── requirements.txt        Python packages (exact versions used for the paper)
├── blurtwist/              the method, as a small library
│   ├── twist.py              ★ the estimator: cepstrum → linear model → robust fit (~200 lines)
│   ├── real.py               real photos: loading, camera model, true velocity from the joint log
│   ├── deblur.py             deblurring with the robot's motion
│   ├── imaging.py            image metrics, warping, burst alignment
│   ├── kinematics.py         robot arm kinematics
│   ├── scene.py, sim.py      simulated scene and blur renderer (MuJoCo)
│   └── config.py             all paths (data/ in, outputs/ out)
├── experiments/            one script per result (real_*, sim_*); the top of each file says what it makes
├── scripts/                quick_test.sh, run_all.sh, compare_numbers.py
├── data/                   ALL the data, ~140 MB (photos, robot logs, depth, calibration) → see data/README.md
├── outputs/                created when you run anything; never edited by hand
├── robot/                  the scripts that recorded the data on the real robot → robot/README.md
├── baselines/              how to re-run the learned baselines (their outputs are already in data/) → baselines/README.md
├── figures_src/            TikZ sources of Figs. 1-2 and make_assets.py, which prepares their images
└── docs/                   the report and poster (PDF); media/ holds the images and GIFs of this page
```

**Where the data is stored:**
- **Photos:** `data/real/captures/20261130/`.
- **Robot log of each photo:** `data/real/captures/blur/<session>/<trial>.json`.
- **Scene depth:** `data/real/depth_pair.npy`.
- **Calibration:** `data/real/captures/blur/calib.json`.

`data/README.md` explains every folder and field.

## Troubleshooting

| Problem | Fix |
|---|---|
| `python3.11: command not found` | install Python 3.11 (python.org, `brew install python@3.11`, conda or uv) |
| MuJoCo error on a Linux server | `export MUJOCO_GL=egl` |
| fonts look different | fine: the figures fall back from Helvetica to Arial / DejaVu Sans |
| want a clean start | `rm -rf .venv outputs` and repeat the quick start |

Tested on macOS (Apple silicon) with Python 3.11.

## Citation

```
@misc{cheng2026blurtwist,
  title  = {BlurTwist: One Blurred Photo Is a Speedometer. Robot-Grounded 6-DoF Camera Velocity from Motion Blur},
  author = {Cheng, Qilong},
  year   = {2026},
  note   = {CSC2529 Computational Imaging course project, University of Toronto}
}
```

MIT License. The FR3 robot model in `data/assets/franka_fr3` is from MuJoCo Menagerie (Apache-2.0).
