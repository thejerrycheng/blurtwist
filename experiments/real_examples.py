"""Example images of the method on real photos, used by experiments/real_method_figures.py (paper Figs.
"real principle", "technique" and "real moves"):

  one photo   a blurred 1/8 s frame of a mixed move (default mix5_1-8_r0), its per-patch blur vectors (cepstrum,
              blue; grey: rejected) over the streaks the robot's log predicts (white), one confident patch on the
              cereal box and its cepstrum, and the scene at rest (calibration centre photo);
  six moves   for each of six camera motions, the photo with 10-30 px of predicted blur that the estimator reads best
              (smallest angular error, nearest 18 px), with its inlier blur vectors over the robot's.

    python experiments/real_examples.py [--tag mix5_1-8_r0 --session 20261130_145927]
Inputs: mb_real_blur.json (experiments/real_benchmark.py), data/real/captures, data/real/depth_pair.npy.
Outputs: outputs/assets/real_blur.jpg, real_vectors.jpg, real_patch.jpg, real_cepstrum.png, real_rig.jpg (the scene at rest),
real_info.json; outputs/assets/real/move_*.jpg, move_info.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist import config  # noqa: E402
from blurtwist import twist as P  # noqa: E402
from blurtwist import real as RB  # noqa: E402

OUT = config.ASSETS
ACCENT = "#0071E3"                                       # measured blur vectors (blue, as in the paper's figures)
ACC = tuple(int(ACCENT[k:k + 2], 16) for k in (1, 3, 5))
PICK = [("pan", "pan right"), ("r_pan", "pan left"), ("roll", "roll"), ("truck", "truck"), ("pedestal", "pedestal"), ("mix2", "mixed move")]


def one_photo(a):
    """The example photo: blurred frame, its blur vectors over the robot's, one patch and its cepstrum."""
    caps = config.CAPTURES; cal = json.loads(config.CALIB.read_text())
    rec = json.loads((caps / "blur" / a.session / f"{a.tag}.json").read_text())
    jpg = caps / rec["photo"]["day"] / rec["photo"]["files"][0]
    st = json.load(open(config.result("mb_real_blur.json")))
    row = next(r for r in st["rows"] if r.get("jpg") == jpg.name)
    img = RB.load_linear(jpg); h = img.shape[0]
    RB.set_camera(h, cal["focal_mm"] / RB.SENSOR_MM * RB.WW)
    Z = np.load(config.DEPTH).astype(float)
    r = RB.estimate(img, rec["tau"], Z)
    o, inl, gt = r["obs"], r["full"]["inl"], np.array(row["gt"])
    disp = lambda x: (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)  # noqa: E731
    Image.fromarray(disp(img)).save(OUT / "real_blur.jpg", quality=93)
    # vectors: predicted from the robot (white) under measured (blue; grey: rejected)
    im = Image.fromarray(disp(img)).convert("RGB"); d = ImageDraw.Draw(im)
    pr = rec["tau"] * P.jac(o[:, 0], o[:, 1], o[:, 4]) @ gt
    for i in range(len(o)):
        c = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY])
        d.line([tuple(c - pr[i] / 2), tuple(c + pr[i] / 2)], fill=(255, 255, 255), width=7)
        d.line([tuple(c - o[i, 2:4] / 2), tuple(c + o[i, 2:4] / 2)], fill=tuple(int(ACCENT[k:k + 2], 16) for k in (1, 3, 5)) if inl[i] else (150, 150, 150), width=3)
    im.save(OUT / "real_vectors.jpg", quality=93)
    # one confident inlier patch on the box and its cepstrum
    onbox = (o[:, 0] + P.CX > 250) & (o[:, 0] + P.CX < 580) & (o[:, 1] + P.CY > 455) & (o[:, 1] + P.CY < 725)   # the cereal box
    k = int(np.argmax(o[:, 5] * inl * (onbox + 0.01)))
    x0, y0 = int(o[k, 0] + P.CX - P.PATCH / 2 + 0.5), int(o[k, 1] + P.CY - P.PATCH / 2 + 0.5)
    p = img[y0:y0 + P.PATCH, x0:x0 + P.PATCH]
    Image.fromarray(disp(p)).resize((P.PATCH * 8, P.PATCH * 8), Image.LANCZOS).save(OUT / "real_patch.jpg", quality=93)
    n = P.PATCH; w = np.hanning(n)
    g = (p.mean(-1) - p.mean()) * np.outer(w, w)
    Pw = np.abs(np.fft.fft2(g)) ** 2
    C = np.fft.fftshift(np.real(np.fft.ifft2(np.log(Pw + 1e-3 * Pw.mean() + 1e-20))))
    c, R = n // 2, 28
    Cc = C[c - R:c + R + 1, c - R:c + R + 1].copy(); Cc[R - 1:R + 2, R - 1:R + 2] = 0
    fig, ax = plt.subplots(figsize=(6, 6)); v = np.abs(Cc).max()
    ax.imshow(Cc, cmap="RdGy", vmin=-v, vmax=v, extent=[-R - .5, R + .5, R + .5, -R - .5], interpolation="nearest")
    dx, dy = o[k, 2], o[k, 3]
    for sgn in (1, -1):
        ax.plot(sgn * dx, sgn * dy, "o", ms=26, mfc="none", mec=ACCENT, mew=4)
    ax.annotate("", xy=(dx, dy), xytext=(-dx, -dy), arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=3))
    ax.set_xlabel("shift x (px)"); ax.set_ylabel("shift y (px)"); ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
    fig.savefig(OUT / "real_cepstrum.png", bbox_inches="tight", transparent=True, dpi=450); plt.close(fig)
    # the scene as the camera on the arm sees it at rest (calibration centre photo), for the rig illustration
    cc = Path(cal["centre_jpg"]); cc = caps / cc.parent.name / cc.name
    rig = Image.open(cc).convert("RGB"); W_, H_ = rig.size
    rig.crop((0, int(0.08 * H_), W_, int(0.08 * H_) + int(W_ / 2.0))).save(OUT / "real_rig.jpg", quality=93)
    info = dict(tag=a.tag, shutter=rec["shutter"], n_patch=int(len(o)), n_in=int(inl.sum()), ew=row["full"]["ew"], ev=row["full"]["ev"],
                w_true=float(np.rad2deg(np.linalg.norm(gt[3:]))), d_len=float(np.hypot(dx, dy)), w=img.shape[1], h=h)
    json.dump(info, open(OUT / "real_info.json", "w"), indent=1)
    print(info)


def six_moves():
    """One photo per camera motion with its blur vectors over the robot's, and that photo's twist error."""
    caps = config.CAPTURES; cal = json.loads(config.CALIB.read_text())
    st = json.load(open(config.result("mb_real_blur.json"))); Z = np.load(config.DEPTH).astype(float)
    OUT = config.ASSETS / "real"; OUT.mkdir(parents=True, exist_ok=True)
    info = []
    for k, (tw, lab) in enumerate(PICK):
        c = [r for r in st["rows"] if r["tag"].rsplit("_", 2)[0] == tw and 10 <= r["blur_px"] <= 30]
        r = min(c, key=lambda r: r["full"]["ew"] + abs(r["blur_px"] - 18) / 20)
        img = RB.load_linear(caps / "20261130" / r["jpg"]); RB.set_camera(img.shape[0], cal["focal_mm"] / RB.SENSOR_MM * RB.WW)
        e = RB.estimate(img, r["tau"], Z); o, inl, gt = e["obs"], e["full"]["inl"], np.array(r["gt"])
        im = Image.fromarray((np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).convert("RGB"); d = ImageDraw.Draw(im)
        pr = r["tau"] * P.jac(o[:, 0], o[:, 1], o[:, 4]) @ gt
        for i in range(len(o)):
            if not inl[i]: continue
            cc = np.array([o[i, 0] + P.CX, o[i, 1] + P.CY])
            d.line([tuple(cc - pr[i] / 2), tuple(cc + pr[i] / 2)], fill=(255, 255, 255), width=7)
            d.line([tuple(cc - o[i, 2:4] / 2), tuple(cc + o[i, 2:4] / 2)], fill=ACC, width=4)
        im.save(OUT / f"move_{k}.jpg", quality=92)
        info.append(dict(label=lab, shutter=r["shutter"], ew=r["full"]["ew"], ev=r["full"]["ev"], file=f"move_{k}.jpg"))
        print(lab, r["tag"], round(r["full"]["ew"], 2))
    json.dump(info, open(OUT / "move_info.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="mix5_1-8_r0"); ap.add_argument("--session", default="20261130_145927")
    a = ap.parse_args()
    one_photo(a)
    six_moves()


if __name__ == "__main__":
    main()
