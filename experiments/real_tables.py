"""Paper Table "bench" (mb_real_bench.tex: twist, deblurring, burst) and the macros mb_real_app_numbers.tex
(calibration, stereo depth, deblurring, timing, bursts, designed motion), from the JSON files the experiments write:
mb_real_stats.json (real_stats.py), mb_real_deblur.json (real_deblur.py), mb_real_sync.json (real_sync.py),
mb_real_show_burst_native*.json (real_burst.py), mb_real_design.json (real_design.py), depth_pair.json
(real_depth_pair.py) and the calibration data/real/captures/blur/calib.json (robot/blur_calib.py). Each input is the
local run's copy in outputs/results if present, else the shipped reference copy (blurtwist/config.py: result).

    python experiments/real_tables.py
Outputs: outputs/numbers/mb_real_app_numbers.tex, outputs/numbers/mb_real_bench.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402


def load(p):
    p = config.CALIB if p == "calib.json" else config.result(p)
    return json.loads(p.read_text()) if p.exists() else None


def ci3(s, k, fmt):
    m, lo, hi = s[k]
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def main():
    m = {}
    cal = load("calib.json")
    m.update(CalZ=f"{cal['z_m']:.2f}", CalPupil=f"{1e3 * cal['pupil_z_m']:.0f}", CalLead=f"{1e3 * cal['lead_s']:.0f}",
             CalLeadLo=f"{1e3 * cal['lead_iqr_s'][0]:.0f}", CalLeadHi=f"{1e3 * cal['lead_iqr_s'][1]:.0f}", CalLeadN=cal.get("lead_n", 0),
             CalFpx=f"{cal['f_px']:.0f}")
    dp = load("depth_pair.json"); q = dp["z_percentiles_m"]
    m.update(DpValid=f"{100 * dp['valid_frac']:.0f}", DpZlo=f"{q[0]:.2f}", DpZmed=f"{q[2]:.2f}", DpZhi=f"{q[4]:.2f}", DpBase=f"{1e3 * dp['baseline_m']:.0f}")
    st = load("mb_real_stats.json")
    W, V = 15.0, 150.0
    m.update(RsMotions=12, RsEwPct=f"{100 * st['in_range']['ew'][0] / W:.0f}", RsEvPct=f"{100 * st['in_range']['ev'][0] / V:.0f}",
             RsRevEw=f"{st['in_range_reversed']['ew'][0]:.2f}", RsHalfEw=f"{st['in_range_speed']['x0.5']['ew'][0]:.2f}",
             RsDoubleEw=f"{st['in_range_speed']['x2']['ew'][0]:.2f}", RsShortEw=f"{st['by_shutter']['1/60']['ew'][0]:.1f}",
             RsShortEv=f"{st['by_shutter']['1/60']['ev'][0]:.0f}")
    ap = sorted(st.get("aperture", []), key=lambda r: float(r["f"]))
    if ap:
        m.update(ApRealWide=f"{ap[0]['ew']:.1f}", ApRealSmall=f"{np.median([r['ew'] for r in ap if float(r['f']) >= 5.6]):.1f}",
                 ApRealRot=f"{max(r['ew_rot'] for r in ap):.1f}")
    # deblurring
    d = load("mb_real_deblur.json")["rows"]
    def grp(lo, hi):
        return [r for r in d if lo <= r["blur_box_px"] < hi]
    for key, (lo, hi) in {"S": (10, 20), "M": (20, 35), "L": (35, 60), "X": (60, 1e9)}.items():
        g = grp(lo, hi)
        med = lambda k: float(np.median([r[k] for r in g if k in r]))  # noqa: E731
        m.update({f"Db{key}N": len(g), f"Db{key}Blur": f"{med('psnr_blurred'):.1f}", f"Db{key}Path": f"{med('psnr_ours'):.1f}", f"Db{key}Const": f"{med('psnr_box_model'):.1f}",
                  f"Db{key}SsBlur": f"{med('ssim_blurred'):.3f}", f"Db{key}SsPath": f"{med('ssim_ours'):.3f}", f"Db{key}SsConst": f"{med('ssim_box_model'):.3f}",
                  f"Db{key}WinConst": sum(r["ssim_box_model"] > r["ssim_blurred"] for r in g), f"Db{key}WinPath": sum(r["ssim_ours"] > r["ssim_blurred"] for r in g)})
        n_n = [r for r in g if "psnr_nafnet" in r]
        if n_n:
            m.update({f"Db{key}Naf": f"{np.median([r['psnr_nafnet'] for r in n_n]):.1f}", f"Db{key}SsNaf": f"{np.median([r['ssim_nafnet'] for r in n_n]):.3f}",
                      f"Db{key}NafN": len(n_n), f"Db{key}WinNaf": sum(r["ssim_nafnet"] > r["ssim_blurred"] for r in n_n)})
    m.update(DbN=len(d), DbBestGain=f"{max(r['psnr_box_model'] - r['psnr_blurred'] for r in d):+.1f}",
             DbBestPathGain=f"{max(r['psnr_ours'] - r['psnr_blurred'] for r in d):+.1f}")
    sy = load("mb_real_sync.json")
    if sy:
        dd = np.array([r["delta_ms"] for r in sy["rows"] if r["tau"] <= 0.25])
        m.update(SyN=len(dd), SyMed=f"{np.median(dd):+.0f}", SyLo=f"{np.percentile(dd, 25):+.0f}", SyHi=f"{np.percentile(dd, 75):+.0f}")
    # bursts
    for tag, f in (("A", "mb_real_show_burst_native.json"), ("B", "mb_real_show_burst_native_b.json")):
        b = load(f)
        if b:
            m.update({f"Bn{tag}Single": f"{b['single']:.1f}", f"Bn{tag}Image": f"{b['image']:.1f}", f"Bn{tag}Robot": f"{b['robot']:.1f}", f"Bn{tag}Hdr": f"{b['hdrplus']:.1f}",
                      f"Bn{tag}SsSingle": f"{b['ssim_single']:.3f}", f"Bn{tag}SsImage": f"{b['ssim_image']:.3f}", f"Bn{tag}SsRobot": f"{b['ssim_robot']:.3f}", f"Bn{tag}SsHdr": f"{b['ssim_hdrplus']:.3f}",
                      f"Bn{tag}NoiseRatio": f"{b['noise_single'] / b['noise_robot']:.1f}", f"Bn{tag}Epe": f"{b['epe_px_native']:.1f}", f"Bn{tag}Shutter": b["burst_shutter"], f"Bn{tag}N": b["n"]})
    ds = load("mb_real_design.json")
    m.update(DzStillW=ds["still_f22"]["w"], DzCircW=ds["orbit_circle"]["w"], DzCircH=ds["orbit_circle"]["h"],
             DzMid=f"{ds['ramp_pan_mid']['sharp_rel']:.2f}", DzStart=f"{ds['ramp_pan_start']['sharp_rel']:.2f}")
    config.write_macros(config.NUM / "mb_real_app_numbers.tex", m, "experiments/real_tables.py")

    # benchmark table (three blocks)
    s, ia = st["in_range"], st.get("iaai_in_range")
    L = [r"\begin{tabularx}{\linewidth}{@{}ll*{3}{Y}@{}}", r"\toprule",
         r"\multicolumn{5}{@{}l}{\textbf{(a) 6-DoF twist from one frame}, " + f"{s['n']}" + r" real frames with 5--35\,px of blur; median [95\% CI]} \\",
         r"\rowcolor{applegray!20}\textbf{Method} & \textbf{Depth} & \textbf{$\bom$ error ($^\circ$/s)} & \textbf{$\mathbf v$ error (mm/s)} & \textbf{Direction ($^\circ$)} \\", r"\midrule"]
    if ia:
        L.append(r"Image as an IMU~\cite{chen2025image} & learned & " + ci3(ia, "ew", "{:.2f}") + " & " + ci3(ia, "ev", "{:.0f}") + " & " + f"{ia['dir_deg'][0]:.1f}" + r" \\")
    pl = st["plane_in_range"]; ro = st["in_range_rot_only"]
    L.append(r"Ours, rotation only~\cite{klein2005single} & -- & " + ci3(ro, "ew", "{:.2f}") + r" & -- & -- \\")
    L.append(r"Ours, one plane & calibrated & " + ci3(pl, "ew", "{:.2f}") + " & " + ci3(pl, "ev", "{:.0f}") + " & " + f"{pl['dir_deg'][0]:.1f}" + r" \\")
    L.append(r"\rowcolor{bestoverall}\textbf{Ours} & robot stereo & \textbf{" + ci3(s, "ew", "{:.2f}") + r"} & \textbf{" + ci3(s, "ev", "{:.0f}") + r"} & \textbf{" + f"{s['dir_deg'][0]:.1f}" + r"} \\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textbf{(b) Deblurring}, box region against the frame at rest; median PSNR (dB) / SSIM; frames by blur length} \\",
          r"\rowcolor{applegray!20}\textbf{Method} & & \textbf{10--20\,px (n\,=\," + str(m["DbSN"]) + r")} & \textbf{20--35\,px (n\,=\," + str(m["DbMN"]) + r")} & \textbf{$>$35\,px (n\,=\," + str(m["DbLN"] + m["DbXN"]) + r")} \\", r"\midrule"]
    def big(k):
        g = [r for r in d if r["blur_box_px"] >= 35 and k in r]
        return f"{np.median([r[k] for r in g]):.1f} / {np.median([r[k.replace('psnr', 'ssim')] for r in g]):.3f}"
    def cell(k, g):
        v = [r for r in g if k in r]
        return (np.median([r[k] for r in v]), np.median([r[k.replace("psnr", "ssim")] for r in v])) if v else None
    groups = [grp(10, 20), grp(20, 35), [r for r in d if r["blur_box_px"] >= 35]]
    meth = [("Blurred input", "", "psnr_blurred"), (r"NAFNet~\cite{chen2022simple} (GoPro)", "blind", "psnr_nafnet"),
            (r"\textbf{Ours (A)}, constant twist", "robot", "psnr_box_model"), (r"\textbf{Ours (B)}, logged path", "robot", "psnr_ours")]
    vals = {k: [cell(k, g) for g in groups] for _, _, k in meth}
    for nm, dep, k in meth:
        cs = []
        for gi in range(3):
            v = vals[k][gi]
            if v is None:
                cs.append("--"); continue
            bp = max(vals[q][gi][0] for _, _, q in meth if vals[q][gi]); bs = max(vals[q][gi][1] for _, _, q in meth if vals[q][gi])
            ps = f"{v[0]:.1f}" if v[0] < bp else r"\textbf{" + f"{v[0]:.1f}" + "}"
            ss = f"{v[1]:.3f}" if v[1] < bs else r"\textbf{" + f"{v[1]:.3f}" + "}"
            cs.append(f"{ps} / {ss}")
        L.append((r"\rowcolor{bestoverall}" if nm.startswith(r"\textbf{Ours") else "") + f"{nm} & {dep} & " + " & ".join(cs) + r" \\")
    L += [r"\midrule", r"\multicolumn{5}{@{}l}{\textbf{(c) Low-light burst}, 9 frames at 1/2000\,s, box region at full resolution against a 1/4\,s frame; PSNR (dB) / SSIM} \\",
          r"\rowcolor{applegray!20}\textbf{Method} & \textbf{Alignment} & \textbf{Burst 1} & \textbf{Burst 2} & \\", r"\midrule"]
    KS = ("Single", "Image", "Hdr", "Robot")
    def bb(t, k, ss=""):
        v = m.get(f"Bn{t}{ss}{k}", "--")
        best = max(float(m[f"Bn{t}{ss}{q}"]) for q in KS if f"Bn{t}{ss}{q}" in m)
        return r"\textbf{" + v + "}" if v != "--" and float(v) >= best else v
    for k, nm, al in (("Single", "One frame", "--"), ("Image", "Average", "global shift"), ("Hdr", r"HDR+-style~\cite{hasinoff2016burst}", "tiles"), ("Robot", r"\textbf{Ours}", "robot poses + depth")):
        L.append((r"\rowcolor{bestoverall}" if k == "Robot" else "") + f"{nm} & {al} & {bb('A', k)} / {bb('A', k, 'Ss')} & {bb('B', k)} / {bb('B', k, 'Ss')} & " + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}"]
    (config.NUM / "mb_real_bench.tex").write_text("\n".join(L) + "\n")
    print(f"{len(m)} macros -> outputs/numbers/mb_real_app_numbers.tex; table -> outputs/numbers/mb_real_bench.tex")


if __name__ == "__main__":
    main()
