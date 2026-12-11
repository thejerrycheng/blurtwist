"""Paper figures of the method on real photos and the per-condition breakdown table:

  mb_real_principle.pdf   Fig. "The method on one real photo": a blurred 1/8 s frame and its per-patch blur vectors
                          (cepstrum, blue) over the streaks the robot log predicts (white);
  mb_real_moves.pdf       Fig. "real moves": six camera motions read from real frames, with each frame's twist error;
  mb_real_breakdown.tex   Table "breakdown": twist errors by motion, direction, speed and shutter, ours vs Image as an IMU.

    python experiments/real_method_figures.py
Inputs: outputs/assets (experiments/real_examples.py), mb_real_stats.json (experiments/real_stats.py).
Outputs: outputs/figures/{mb_real_principle,mb_real_moves}.pdf, outputs/numbers/mb_real_breakdown.tex.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402

A, F = config.ASSETS, config.FIG


def principle():
    """Fig. "real principle": (a) a blurred 1/8 s frame, (b) its blur vectors (blue) over the robot's (white)."""
    RI = json.load(open(A / "real_info.json"))
    mb_style.apply()
    a, b = Image.open(A / "real_blur.jpg"), Image.open(A / "real_vectors.jpg")
    W, gap, top = 3.4, 0.05, 0.19
    pw = (W - gap) / 2; ph = pw * a.size[1] / a.size[0]
    fig = plt.figure(figsize=(W, ph + top)); H = fig.get_figheight()
    for i, (im, t) in enumerate(((a, f"(a) real photo, {RI['shutter']} s"), (b, "(b) streaks vs robot"))):
        ax = fig.add_axes([i * (pw + gap) / W, 0, pw / W, ph / H]); ax.imshow(im); ax.axis("off"); ax.set_title(t)
    fig.savefig(F / "mb_real_principle.pdf", dpi=400); plt.close(fig)


def extra():
    mb_style.apply(); plt.rcParams.update({"axes.grid": False, "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold", "mathtext.bfit": "Helvetica:bold:italic", "mathtext.sf": "Helvetica"})  # Helvetica math in the diagrams
    # Fig. "real moves": reading the move on real frames, six motions
    MI = json.load(open(A / "real/move_info.json"))
    _iw, _ih = Image.open(A / "real" / MI[0]["file"]).size; _pw = (7.0 - 2 * 0.06) / 3; _ph = _pw * _ih / _iw
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 2 * _ph + 0.42), gridspec_kw=dict(wspace=0.03, hspace=0.12))
    for i, (a, m) in enumerate(zip(axs.ravel(), MI)):
        a.imshow(Image.open(A / "real" / m["file"])); a.axis("off")
        a.set_title(f"({chr(97 + i)}) {m['label']}, {m['shutter']} s", fontsize=8, loc="left", pad=2)
        a.text(0.02, 0.04, f"error {m['ew']:.2f}°/s, {m['ev']:.0f} mm/s", transform=a.transAxes, fontsize=7, color="white",
               bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.6, lw=0))
    fig.subplots_adjust(left=0.0, right=1.0, top=1 - 0.2 / (2 * _ph + 0.42), bottom=0.0); fig.savefig(F / "mb_real_moves.pdf", dpi=300); plt.close(fig)
    # Table "breakdown": real twist errors per condition (motion, direction, speed, shutter), ours vs Image as an IMU
    st = json.load(open(config.result("mb_real_stats.json")))
    f2 = lambda s: f"{s['ew'][0]:.2f} [{s['ew'][1]:.2f}, {s['ew'][2]:.2f}]"   # noqa: E731
    f1 = lambda s: f"{s['ev'][0]:.0f}"   # noqa: E731
    L = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule", r"\rowcolor{applegray!20}\textbf{Group} & \textbf{Condition} & \textbf{n} & \makecell{\textbf{$e_\omega$ ($^\circ$/s)}\\\textbf{median [95\% CI]}} & \textbf{$e_v$ (mm/s)} \\", r"\midrule"]
    for k, s in st["in_range_by_motion"].items():
        if s["n"]: L.append(f"Motion & {k} & {s['n']} & {f2(s)} & {f1(s)} \\\\")
    L.append(f"Motion & mixed (6 twists) & {st['in_range_mixed']['n']} & {f2(st['in_range_mixed'])} & {f1(st['in_range_mixed'])} \\\\")
    L.append(r"\midrule")
    L.append(f"Direction & as commanded (pure) & {st['in_range_forward_pure']['n']} & {f2(st['in_range_forward_pure'])} & {f1(st['in_range_forward_pure'])} \\\\")
    L.append(f"Direction & reversed & {st['in_range_reversed']['n']} & {f2(st['in_range_reversed'])} & {f1(st['in_range_reversed'])} \\\\")
    L.append(r"\midrule")
    for k, nm in (("x0.5", "half (7.5$^\\circ$/s, 75\\,mm/s)"), ("x1", "nominal (15$^\\circ$/s, 150\\,mm/s)"), ("x2", "double (30$^\\circ$/s, 300\\,mm/s)")):
        s = st["in_range_speed"][k]
        if s["n"]: L.append(f"Speed & {nm} & {s['n']} & {f2(s)} & {f1(s)} \\\\")
    L.append(r"\midrule")
    ia = st["iaai_by_shutter"]
    for k, s in st["by_shutter"].items():
        L.append(f"Shutter (all) & {k}\\,s, IMU-net {ia[k]['ew'][0]:.1f} & {s['n']} & {f2(s)} & {f1(s)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (config.NUM / "mb_real_breakdown.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    principle()
    extra()
    print("wrote outputs/figures/{mb_real_principle,mb_real_moves}.pdf, outputs/numbers/mb_real_breakdown.tex")
