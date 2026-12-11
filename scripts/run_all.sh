#!/usr/bin/env bash
# Regenerate every figure, table and number of the report from the shipped data, then compare them with the paper.
#   bash scripts/run_all.sh          everything (about 1.2 h)
#   bash scripts/run_all.sh real     real-robot results only (about 25 min)
#   bash scripts/run_all.sh sim      simulation study only (about 45 min)
#   bash scripts/run_all.sh figs     Figs. 1-2 only (needs LuaLaTeX)
# Outputs: outputs/figures (figures), outputs/numbers (LaTeX numbers and tables), outputs/results (JSON).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
[ -x .venv/bin/python ] && PY=.venv/bin/python
[ "$(uname)" = Linux ] && export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MPLBACKEND=Agg
run() { echo; echo "== $*"; "$PY" "$@"; }

real() {
  run experiments/real_depth_pair.py                                  # robot stereo depth (Fig. 4b)
  run experiments/real_benchmark.py all_motion                        # twist from each of the 138 photos (Table 1a)
  run experiments/real_benchmark.py all_motion --plane --name mb_real_blur_plane
  run experiments/real_benchmark.py 20261130_151206 --name mb_real_blur_aperture
  run experiments/real_benchmark.py 20261130_150219 --name mb_real_blur_long
  run experiments/real_stats.py                                       # Fig. 8, headline numbers
  run experiments/real_gt_scatter.py                                  # Fig. 9
  run experiments/real_plan_baseline.py                               # Table 5
  run experiments/real_settings.py                                    # Table 6
  run experiments/real_examples.py                                    # example images for Figs. 2-3
  run experiments/real_method_figures.py                              # Figs. 2-3, Table 4
  run experiments/real_gallery.py                                     # Fig. 7
  run experiments/real_sync.py                                        # exposure timing check
  run experiments/real_measure_figure.py                              # Fig. 4
  run experiments/real_deblur.py                                      # Table 1b
  run experiments/report_grids.py                                     # Figs. 5, 10, 12
  run experiments/real_burst.py                                       # Table 1c, Fig. 11 (needs the full-resolution photos)
  run experiments/real_design.py                                      # Fig. 12 numbers
  run experiments/real_orbit.py                                       # Fig. 13
  run experiments/real_tables.py                                      # Table 1, numbers in the text
}
sim() {
  run experiments/sim_pilot.py                                        # simulation study (~3 min)
  run experiments/sim_report_figures.py                               # Fig. 6
  run experiments/sim_validate.py                                     # Table 3
  run experiments/sim_cinema.py                                       # Table 2 (~12 min)
  run experiments/sim_aperture.py                                     # Table 3 (~20 min)
  run experiments/sim_design.py                                       # Table 2 (~10 min)
}
figs() {
  run experiments/fig_hero.py                                         # Figs. 1-2 (needs LuaLaTeX)
}
case "${1:-all}" in
  all)  real; sim; figs ;;
  real) real ;;
  sim)  sim ;;
  figs) figs ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
echo; echo "== your numbers against the paper's"
"$PY" scripts/compare_numbers.py
