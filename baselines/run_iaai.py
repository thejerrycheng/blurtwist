"""Image as an IMU (Chen & Clark, ICCV 2025; github.com/jerredchen/image-as-an-imu, MIT) on the real frames, CPU
(paper Table "bench" (a), Figs. "real twist", "GT scatter", "real gallery"). Setup: see baselines/README.md (clone the
repository into baselines/iaai, weights into baselines/weights).
For every trial record in the given session folders: the pretrained network (segnext_iaai.pth) on the 1280 px working
copy with the calibrated focal length, velocities over the trial's exposure time. Output: one JSON keyed by photo file:
{"v": [m/s, camera frame x right y down z forward], "w": [rad/s], "residual": float}. Seeded (the NMF head uses torch.rand).

    python baselines/run_iaai.py --calib data/real/captures/blur/calib.json --captures data/real/captures \
        --out outputs/iaai.json data/real/captures/blur/all_motion
The shipped data/real/iaai.json is this script's output on the paper's frames.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent / "iaai"))
from iaai.model import Blur2PoseSegNeXtBackbone  # noqa: E402
from iaai.funcs import compute_single_image_velocity  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sessions", nargs="+"); ap.add_argument("--calib", required=True); ap.add_argument("--captures", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--weights", default=str(Path(__file__).resolve().parent / "weights/segnext_iaai.pth"))
a = ap.parse_args()
cal = json.loads(Path(a.calib).read_text())
f_px = cal["focal_mm"] / 35.9 * 1280
torch.manual_seed(0)
model = Blur2PoseSegNeXtBackbone(device="cpu")
model.load_state_dict(torch.load(a.weights, map_location="cpu"), strict=True)
model.eval()
out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
t0 = time.time()
for ses in a.sessions:
    for f in sorted(Path(ses).glob("*_r*.json")):
        rec = json.loads(f.read_text())
        ph = rec.get("photo")
        jpg = ph and next((x for x in ph["files"] if x.lower().endswith(".jpg")), None)
        if not jpg or jpg in out:
            continue
        img = Image.open(Path(a.captures) / ph["day"] / jpg).convert("RGB")
        torch.manual_seed(0)
        with torch.no_grad():
            o = model.infer({"image": img, "fx": f_px, "fy": f_px})
        w, v = compute_single_image_velocity(o["pose"].squeeze(), exposure_time_s=rec["tau"], M=None, device="cpu")
        out[jpg] = {"tag": rec["tag"], "v": v.tolist(), "w": w.tolist(), "residual": float(o["residual"].mean()), "tau": rec["tau"]}
        print(f"  {rec['tag']:22s} |w| {57.2958 * float(w.norm()):6.2f} deg/s |v| {1e3 * float(v.norm()):6.1f} mm/s  ({time.time() - t0:.0f} s)", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
print(len(out), "frames ->", a.out)
