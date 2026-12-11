"""Paper Table "Camera settings" (mb_settings_numbers.tex): how shutter time, aperture, focal length and ISO change the
real twist error.

  shutter   the motion benchmark (f/8), grouped by shutter time: median predicted blur and median e_w over all frames;
  aperture  the 1/15 s pan repeated at f/2.8 ... f/22 (experiments/real_benchmark.py on SES_APERTURE);
  focal     the self-test at 16, 24 and 35 mm: a sharp real photo of a flat poster re-blurred by known twists
            (shipped results data/results/mb_real_blur_selftest_f*.json, from the capture-day self-test);
  focal (controlled)  the self-test changes blur length with f (streaks scale with f at a fixed shutter), so the
            field-of-view effect is isolated analytically: the predicted twist covariance sigma^2 (A^T A)^-1 on the
            estimator's 128 px / 64 px patch grid at 16 and 35 mm, with the shutter chosen so a 15 deg/s pan gives the
            same 12 px blur at both, for a flat scene (0.55 m, the self-test poster) and for the robot's stereo depth.
  ISO       not a free variable: the capture script keeps the exposure constant, ISO = ISO_30 * (1/30)/tau * (N/8)^2,
            snapped to the camera's 1/3-stop steps (robot/blur_capture.py set_iso), so it is reported next to the
            shutter and aperture it follows.

    python experiments/real_settings.py
Output: outputs/numbers/mb_settings_numbers.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402

ISO_STEPS = [100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000, 6400,
             8000, 10000, 12800]
NAME = {"1/60": "Sixty", "1/30": "Thirty", "1/15": "Fifteen", "1/8": "Eight", "1/4": "Four"}
FNUM = {"f2p8": ("TwoEight", 2.8), "f4": ("Four", 4.0), "f5p6": ("FiveSix", 5.6), "f8": ("Eight", 8.0),
        "f11": ("Eleven", 11.0), "f16": ("Sixteen", 16.0), "f22": ("TwentyTwo", 22.0)}


def iso(iso30: float, tau: float, n: float = 8.0) -> int:
    want = iso30 * (1 / 30) / tau * (n / 8.0) ** 2
    return min(ISO_STEPS, key=lambda c: abs(np.log(c / want)))


def session_iso30(name: str) -> float:
    return float(json.load(open(config.CAPTURES / "blur" / name / "session.json"))["args"]["iso_at_30"])


def focal_conditioning(blur_px: float = 12.0, sigma: float = 0.5, w: float = np.radians(15)) -> dict:
    """Field-of-view effect at matched blur: predicted rotation std ratio (35 mm / 16 mm) and corr(v_x, w_y)."""
    Zmap = np.load(config.DEPTH)
    H, W = Zmap.shape
    xs = np.arange(64, W - 63, 64) - (W - 1) / 2
    ys = np.arange(64, H - 63, 64) - (H - 1) / 2
    px, py = [a.ravel() for a in np.meshgrid(xs, ys)]
    zr = np.array([np.nanmedian(Zmap[int(y + (H - 1) / 2) - 64:int(y + (H - 1) / 2) + 64,
                                     int(x + (W - 1) / 2) - 64:int(x + (W - 1) / 2) + 64]) for x, y in zip(px, py)])
    out = {}
    for scene, Z in (("Flat", np.full(len(px), 0.55)), ("Real", zr)):
        sd, corr = {}, {}
        for fmm in (16, 35):
            f = fmm / 35.9 * W
            tau = blur_px / (f * w)
            A = np.zeros((2 * len(px), 6))
            A[0::2] = np.c_[-f / Z, 0 * px, px / Z, px * py / f, -(px ** 2 + f ** 2) / f, py]
            A[1::2] = np.c_[0 * px, -f / Z, py / Z, (py ** 2 + f ** 2) / f, -px * py / f, -px]
            C = sigma ** 2 * np.linalg.inv((tau * A).T @ (tau * A))
            sd[fmm] = np.linalg.norm(np.sqrt(np.diag(C))[3:])
            corr[fmm] = C[0, 4] / np.sqrt(C[0, 0] * C[4, 4])
        out[f"FlRatio{scene}"] = f"{sd[35] / sd[16]:.1f}"
        out[f"FlCorr{scene}Sixteen"] = f"{abs(corr[16]):.2f}"
        out[f"FlCorr{scene}ThirtyFive"] = f"{abs(corr[35]):.3f}"
    return out


def main() -> None:
    m = {}
    d = json.load(open(config.result("mb_real_blur.json")))
    i30 = session_iso30(config.SES_MOTION)
    for sh, key in NAME.items():
        rs = [r for r in d["rows"] if r["shutter"] == sh]
        tau = rs[0]["tau"]
        m[f"Sh{key}Blur"] = f"{np.median([r['blur_px'] for r in rs]):.0f}"
        m[f"Sh{key}Ew"] = f"{np.median([r['full']['ew'] for r in rs]):.1f}"
        m[f"Sh{key}Iso"] = iso(i30, tau)
    a = json.load(open(config.result("mb_real_blur_aperture.json")))
    ia = session_iso30(config.SES_APERTURE)
    for r in a["rows"]:
        tag = r["tag"].split("_")[1]
        if tag in FNUM:
            key, n = FNUM[tag]
            m[f"Ap{key}Ew"] = f"{r['full']['ew']:.1f}"
            m[f"Ap{key}Iso"] = iso(ia, r["tau"], n)
    for f in (16, 24, 35):
        s = json.load(open(config.result(f"mb_real_blur_selftest_f{f}.json")))["summary_in_range"]
        m[f"Fl{ {16: 'Sixteen', 24: 'TwentyFour', 35: 'ThirtyFive'}[f] }Ew"] = f"{s['ew']:.1f}"
    m.update(focal_conditioning())
    config.NUM.mkdir(parents=True, exist_ok=True)
    config.write_macros(config.NUM / "mb_settings_numbers.tex", m, "experiments/real_settings.py")
    for k, v in m.items():
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
