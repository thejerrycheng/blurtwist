"""Statistics of the real-robot twist estimates (paper Fig. "real twist", macros mb_real_numbers.tex, Table "bench" (a)
and the per-condition breakdown table).

Reads the outputs of experiments/real_benchmark.py: mb_real_blur.json (stereo depth) and mb_real_blur_plane.json (one
fronto-parallel plane), both over the same frames, the aperture and long-exposure sets, and the Image-as-an-IMU
baseline on the same frames (data/real/iaai.json, baselines/run_iaai.py). Reports, per condition: n, median angular / linear / direction
error with a 95 % bootstrap interval of the median (10 000 resamples, seed 0), and a paired comparison of stereo vs plane
depth (Wilcoxon signed-rank). Frames are grouped by the blur length the robot's twist predicts at mid-image (the
estimator's working range is 5-35 px).

    python experiments/real_stats.py

Outputs: outputs/results/mb_real_stats.json, outputs/numbers/mb_real_numbers.tex (macros \\Rs..., \\Ia...),
outputs/figures/mb_real_twist.pdf.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config, style as mb_style  # noqa: E402

RNG = np.random.default_rng(0)
LO, HI = 5, 35
ROT = ("pan", "tilt", "roll")
TRA = ("truck", "pedestal", "dolly")


def load(name):
    p = config.result(f"{name}.json")
    return json.loads(p.read_text()) if p.exists() else None


def load_path(p):
    return json.loads(p.read_text()) if p.exists() else None


def ci(x, B=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = np.median(RNG.choice(x, (B, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summ(rows, model="full"):
    out = {"n": len(rows)}
    for k in ("ew", "ev", "dir_deg"):
        out[k] = ci([r[model][k] for r in rows])
    return out


def base(t):
    return t[2:] if t.startswith("r_") else t


def kind(r):
    t = base(r["twist"])
    return "rotation" if t in ROT else "translation" if t in TRA else "mixed"


def main() -> int:
    st, pl = load("mb_real_blur"), load("mb_real_blur_plane")
    ap, lg = load("mb_real_blur_aperture"), load("mb_real_blur_long")
    rows = st["rows"]
    jkey = lambda r: r.get("jpg") or r["tag"]  # noqa: E731
    by_tag_pl = {jkey(r): r for r in pl["rows"]} if pl else {}
    inr = [r for r in rows if LO <= r["blur_px"] <= HI]
    res = {"n_frames": len(rows), "n_in_range": len(inr), "all": summ(rows), "in_range": summ(inr), "in_range_rot_only": summ(inr, "rot")}
    for g in ("rotation", "translation", "mixed"):
        res[f"in_range_{g}"] = summ([r for r in inr if kind(r) == g])
    spd = lambda r: "x0.5" if "_x05_" in r["tag"] else "x2" if "_x2_" in r["tag"] else "x1"  # noqa: E731
    res["in_range_speed"] = {k: summ([r for r in inr if spd(r) == k]) for k in ("x0.5", "x1", "x2")}
    res["in_range_reversed"] = summ([r for r in inr if r["twist"].startswith("r_")])
    res["in_range_forward_pure"] = summ([r for r in inr if not r["twist"].startswith("r_") and base(r["twist"]) in ROT + TRA])
    res["in_range_by_motion"] = {m: summ([r for r in inr if base(r["twist"]) == m]) for m in ROT + TRA}
    bins = [(0, 5), (5, 10), (10, 20), (20, 35), (35, 1e9)]
    res["by_blur"] = [{"lo": lo, "hi": hi, **summ([r for r in rows if lo <= r["blur_px"] < hi])} for lo, hi in bins]
    res["by_shutter"] = {sh: summ([r for r in rows if r["shutter"] == sh]) for sh in sorted({r["shutter"] for r in rows}, key=lambda s: eval(s))}
    if by_tag_pl:
        pairs = [(r["full"]["ew"], by_tag_pl[jkey(r)]["full"]["ew"], r["full"]["ev"], by_tag_pl[jkey(r)]["full"]["ev"]) for r in inr if jkey(r) in by_tag_pl]
        a = np.array(pairs)
        res["plane_in_range"] = summ([by_tag_pl[jkey(r)] for r in inr if jkey(r) in by_tag_pl])
        res["paired"] = dict(n=len(a), p_ew=float(wilcoxon(a[:, 0], a[:, 1]).pvalue), p_ev=float(wilcoxon(a[:, 2], a[:, 3]).pvalue),
                             stereo_better_ew=int((a[:, 0] < a[:, 1]).sum()), stereo_better_ev=int((a[:, 2] < a[:, 3]).sum()))
    ia = load_path(config.IAAI_JSON)
    if ia:                                                   # Image as an IMU (Chen & Clark 2025), pretrained, on the same frames
        vm, wm = st.get("v_mag", 0.15), st.get("w_mag", np.deg2rad(15))
        def errs(est, gt):
            e = min((est - gt, -est - gt), key=lambda q: np.linalg.norm(q[:3]) / vm + np.linalg.norm(q[3:]) / wm)
            return 1e3 * np.linalg.norm(e[:3]), np.rad2deg(np.linalg.norm(e[3:]))
        def dirr(est, gt):
            sc = np.r_[np.ones(3) / vm, np.ones(3) / wm]; x, y = est * sc, gt * sc
            return float(np.rad2deg(np.arccos(np.clip(abs(x @ y) / np.linalg.norm(x) / np.linalg.norm(y), 0, 1))))
        both = []
        for r in rows:
            o = ia.get(r.get("jpg", ""))
            if o is None:
                continue
            est, gt = np.r_[o["v"], o["w"]], np.array(r["gt"])
            ev, ew = errs(est, gt)
            both.append(dict(r, iaai=dict(ev=ev, ew=ew, dir_deg=dirr(est, gt))))
        bi = [r for r in both if LO <= r["blur_px"] <= HI]
        if bi:
            res["iaai_all"], res["iaai_in_range"] = summ(both, "iaai"), summ(bi, "iaai")
            res["ours_on_iaai_in_range"] = summ(bi)
            a_ = np.array([(r["full"]["ew"], r["iaai"]["ew"], r["full"]["ev"], r["iaai"]["ev"]) for r in bi])
            res["iaai_paired"] = dict(n=len(a_), ours_better_ew=int((a_[:, 0] < a_[:, 1]).sum()), ours_better_ev=int((a_[:, 2] < a_[:, 3]).sum()),
                                      p_ew=float(wilcoxon(a_[:, 0], a_[:, 1]).pvalue), p_ev=float(wilcoxon(a_[:, 2], a_[:, 3]).pvalue))
            res["iaai_by_shutter"] = {sh: summ([r for r in both if r["shutter"] == sh], "iaai") for sh in res["by_shutter"]}
    if ap:
        res["aperture"] = [{"tag": r["tag"], "f": r["tag"].split("_")[1].replace("f", "").replace("p", "."), "blur_px": r["blur_px"], "ew": r["full"]["ew"], "ev": r["full"]["ev"],
                            "ew_rot": r["rot"]["ew"], "dir": r["full"]["dir_deg"]} for r in ap["rows"]]
    if lg:
        res["long"] = [{"tag": r["tag"], "shutter": r["shutter"], "blur_px": r["blur_px"], "ew": r["full"]["ew"], "ev": r["full"]["ev"], "dir": r["full"]["dir_deg"],
                        "n_in": r["full"]["n_in"], "n_patch": r["n_patch"]} for r in lg["rows"]]
    json.dump(res, open(config.RES / "mb_real_stats.json", "w"), indent=1)

    f1 = lambda v: f"{v:.1f}"  # noqa: E731
    f2 = lambda v: f"{v:.2f}"  # noqa: E731
    print(f"frames {len(rows)}, in range {len(inr)}")
    for name, s in [("all", res["all"]), ("in range", res["in_range"]), ("in range, rot-only fit", res["in_range_rot_only"])] + \
            [(f"in range, {g}", res[f"in_range_{g}"]) for g in ("rotation", "translation", "mixed")] + ([("in range, plane depth", res["plane_in_range"])] if by_tag_pl else []):
        print(f"  {name:26s} n {s['n']:3d} | dw {s['ew'][0]:.2f} [{s['ew'][1]:.2f}, {s['ew'][2]:.2f}] deg/s | dv {s['ev'][0]:.1f} [{s['ev'][1]:.1f}, {s['ev'][2]:.1f}] mm/s | dir {s['dir_deg'][0]:.1f} [{s['dir_deg'][1]:.1f}, {s['dir_deg'][2]:.1f}] deg")
    for k, s_ in list(res["in_range_speed"].items()) + [("reversed", res["in_range_reversed"]), ("forward pure", res["in_range_forward_pure"])] + list(res["in_range_by_motion"].items()):
        if s_["n"]:
            print(f"  in range, {k:12s} n {s_['n']:3d} | dw {s_['ew'][0]:.2f} [{s_['ew'][1]:.2f}, {s_['ew'][2]:.2f}] | dv {s_['ev'][0]:.1f} | dir {s_['dir_deg'][0]:.1f}")
    for b in res["by_blur"]:
        print(f"  blur {b['lo']:>3}-{b['hi'] if b['hi'] < 1e8 else 'inf':>3} px: n {b['n']:3d} dw {b['ew'][0]:.2f} dv {b['ev'][0]:.1f} dir {b['dir_deg'][0]:.1f}")
    for sh, s in res["by_shutter"].items():
        print(f"  shutter {sh:6s}: n {s['n']:3d} dw {s['ew'][0]:.2f} [{s['ew'][1]:.2f}, {s['ew'][2]:.2f}] dv {s['ev'][0]:.1f} dir {s['dir_deg'][0]:.1f}")
    if "iaai_in_range" in res:
        for nm, s_ in (("Image as an IMU, all", res["iaai_all"]), ("Image as an IMU, in range", res["iaai_in_range"]), ("ours, same frames", res["ours_on_iaai_in_range"])):
            print(f"  {nm:26s} n {s_['n']:3d} | dw {s_['ew'][0]:.2f} [{s_['ew'][1]:.2f}, {s_['ew'][2]:.2f}] | dv {s_['ev'][0]:.1f} [{s_['ev'][1]:.1f}, {s_['ev'][2]:.1f}] | dir {s_['dir_deg'][0]:.1f}")
        q = res["iaai_paired"]
        print(f"  ours vs Image as an IMU (n {q['n']}): ours better in {q['ours_better_ew']} (dw), {q['ours_better_ev']} (dv); Wilcoxon p = {q['p_ew']:.1e}, {q['p_ev']:.1e}")
    if by_tag_pl:
        p = res["paired"]
        print(f"  stereo vs plane, paired (n {p['n']}): stereo better in {p['stereo_better_ew']} (dw) and {p['stereo_better_ev']} (dv) frames; Wilcoxon p = {p['p_ew']:.1e} (dw), {p['p_ev']:.1e} (dv)")

    macros = {"RsN": len(rows), "RsNin": len(inr), "RsEw": f2(res["in_range"]["ew"][0]), "RsEwLo": f2(res["in_range"]["ew"][1]), "RsEwHi": f2(res["in_range"]["ew"][2]),
              "RsEv": f1(res["in_range"]["ev"][0]), "RsEvLo": f1(res["in_range"]["ev"][1]), "RsEvHi": f1(res["in_range"]["ev"][2]),
              "RsDir": f1(res["in_range"]["dir_deg"][0]), "RsEwRot": f2(res["in_range_rot_only"]["ew"][0]), "RsEwAll": f2(res["all"]["ew"][0]), "RsEvAll": f1(res["all"]["ev"][0])}
    for g, key in (("rotation", "Rot"), ("translation", "Tra"), ("mixed", "Mix")):
        s = res[f"in_range_{g}"]
        macros.update({f"Rs{key}N": s["n"], f"Rs{key}Ew": f2(s["ew"][0]), f"Rs{key}Ev": f1(s["ev"][0]), f"Rs{key}Dir": f1(s["dir_deg"][0])})
    if by_tag_pl:
        s, p = res["plane_in_range"], res["paired"]
        macros.update({"RsPlEw": f2(s["ew"][0]), "RsPlEv": f1(s["ev"][0]), "RsPlDir": f1(s["dir_deg"][0]), "RsPairN": p["n"], "RsPairBetter": p["stereo_better_ew"],
                       "RsPairP": f"{p['p_ew']:.0e}".replace("e-0", "e-").replace("e-", r"\times10^{-") + "}"})
    if "iaai_in_range" in res:
        s_, q = res["iaai_in_range"], res["iaai_paired"]
        macros.update({"IaEw": f2(s_["ew"][0]), "IaEwLo": f2(s_["ew"][1]), "IaEwHi": f2(s_["ew"][2]), "IaEv": f1(s_["ev"][0]), "IaDir": f1(s_["dir_deg"][0]),
                       "IaN": q["n"], "IaBetter": q["ours_better_ew"], "IaBetterV": q["ours_better_ev"], "IaEwAll": f2(res["iaai_all"]["ew"][0]), "IaEvAll": f1(res["iaai_all"]["ev"][0]),
                       "IaP": f"{q['p_ew']:.0e}".replace("e-0", "e-").replace("e-", r"\times10^{-") + "}"})
    config.write_macros(config.NUM / "mb_real_numbers.tex", macros, "experiments/real_stats.py")

    # figure: (a) error vs predicted blur length, stereo vs plane; (b) error by shutter; (c) aperture ladder
    mb_style.apply()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    a0 = axs[0]
    b_ = np.array([r["blur_px"] for r in rows]); e_ = np.array([r["full"]["ew"] for r in rows])
    a0.axvspan(LO, HI, color="0.93", lw=0)
    if by_tag_pl:
        ep = np.array([by_tag_pl[jkey(r)]["full"]["ew"] if jkey(r) in by_tag_pl else np.nan for r in rows])
        a0.plot(b_, ep, "s", ms=2.8, mfc="none", color=mb_style.MUTED, label="ours, one plane")
    a0.plot(b_, e_, "o", ms=3.0, color=mb_style.OURS, label="ours, stereo depth")
    ia_ = load_path(config.IAAI_JSON)
    if ia_:
        bi, ei = [], []
        for r in rows:
            o = ia_.get(r.get("jpg", ""))
            if o is None:
                continue
            gt = np.array(r["gt"]); est = np.r_[o["v"], o["w"]]
            e1, e2 = np.rad2deg(np.linalg.norm(est[3:] - gt[3:])), np.rad2deg(np.linalg.norm(-est[3:] - gt[3:]))
            bi.append(r["blur_px"]); ei.append(min(e1, e2))
        a0.plot(bi, ei, "^", ms=2.6, mfc="none", color=mb_style.BASE, alpha=0.8, label="Image as an IMU")
    a0.set_xscale("log"); a0.set_yscale("log"); a0.set_xlabel("predicted blur (px)", labelpad=1); a0.set_ylabel("angular error (deg/s)", labelpad=1)
    a0.set_title("(a) error vs blur length", fontsize=8, loc="left", pad=3); a0.legend(fontsize=6.5, loc="upper right", borderpad=0.2, handlelength=1)
    a1 = axs[1]
    shs = list(res["by_shutter"])
    for i, sh in enumerate(shs):
        v = [r["full"]["ew"] for r in rows if r["shutter"] == sh]
        a1.plot(np.full(len(v), i) + RNG.uniform(-0.15, 0.15, len(v)), v, "o", ms=2.2, color=mb_style.OURS, alpha=0.6)
        m, lo, hi = res["by_shutter"][sh]["ew"]
        a1.errorbar(i + 0.3, m, yerr=[[m - lo], [hi - m]], fmt="_", color=mb_style.INK, ms=8, capsize=2, lw=0.9)
    a1.set_yscale("log"); a1.set_xticks(range(len(shs))); a1.set_xticklabels(shs, fontsize=6.5); a1.set_xlabel("shutter (s)", labelpad=1)
    a1.set_title("(b) by shutter, median + 95% CI", fontsize=8, loc="left", pad=3)
    a2 = axs[2]
    if ap:
        A = sorted(res["aperture"], key=lambda r: float(r["f"]))
        x = [float(r["f"]) for r in A]
        a2.plot(x, [r["ew"] for r in A], "o-", color=mb_style.OURS, ms=3, lw=1, label="6-DoF")
        a2.plot(x, [r["ew_rot"] for r in A], "s--", color=mb_style.MUTED, ms=2.8, mfc="none", lw=0.9, label="rotation only")
        a2.set_xscale("log"); a2.set_xticks(x); a2.set_xticklabels([f"{v:g}" for v in x], fontsize=6.5); a2.minorticks_off()
        a2.set_xlabel("f-number (pan, 1/15 s)", labelpad=1); a2.legend(fontsize=6.5, borderpad=0.2, handlelength=1)
    a2.set_title("(c) aperture", fontsize=8, loc="left", pad=3)
    for ax in axs:
        ax.tick_params(length=2, pad=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(config.FIG / "mb_real_twist.pdf", dpi=300); plt.close(fig)
    print("wrote outputs/results/mb_real_stats.json, outputs/numbers/mb_real_numbers.tex, outputs/figures/mb_real_twist.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
