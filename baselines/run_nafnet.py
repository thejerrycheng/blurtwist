"""NAFNet (Chen et al., ECCV 2022; github.com/megvii-research/NAFNet, MIT), width-32 model trained on GoPro, as the
learned blind-deblurring baseline on the real 1280 px working copies (paper Table "bench" (b)). CPU / Apple MPS.
Setup: see baselines/README.md (clone the repository into baselines/nafnet, weights into baselines/weights).

    python baselines/run_nafnet.py --out outputs/nafnet data/real/captures/20261130/*_r0.jpg
    python experiments/real_deblur.py --nafnet outputs/nafnet
Writes <out>/<name>.png (8-bit sRGB, same size). Skips files already done.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
import types, importlib.util  # noqa: E401
ARCH = Path(__file__).resolve().parent / "nafnet/basicsr/models/archs"
for m in ("basicsr", "basicsr.models", "basicsr.models.archs"):            # skip basicsr's package imports (cv2 etc.)
    sys.modules[m] = types.ModuleType(m); sys.modules[m].__path__ = []
def _load(name):
    spec = importlib.util.spec_from_file_location(f"basicsr.models.archs.{name}", ARCH / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); return mod
import logging  # noqa: E402
sys.modules["basicsr.utils"] = types.ModuleType("basicsr.utils"); sys.modules["basicsr.utils"].get_root_logger = lambda *a, **k: logging.getLogger("nafnet")
_load("arch_util"); _load("local_arch")
NAFNet = _load("NAFNet_arch").NAFNet

ap = argparse.ArgumentParser(); ap.add_argument("imgs", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--weights", default=str(Path(__file__).resolve().parent / "weights/NAFNet-GoPro-width32.pth"))
a = ap.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = NAFNet(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
net.load_state_dict(torch.load(a.weights, map_location="cpu")["params"]); net.eval().to(dev)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
for f in a.imgs:
    o = out / (Path(f).stem + ".png")
    if o.exists():
        continue
    x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        y = net(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save(o)
    print(f"  {Path(f).name} ({time.time() - t0:.0f} s, {dev})", flush=True)
