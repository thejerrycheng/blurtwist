# Learned baselines (optional)

The two learned baselines of the paper run in their own environment (PyTorch). Their outputs on the paper's frames
are shipped, so nothing here is needed to reproduce the paper:

| Baseline | Paper | Shipped output | Used by |
|---|---|---|---|
| Image as an IMU (Chen & Clark, ICCV 2025), SegNeXt checkpoint | Table 1(a), Table 5, Figs. 7-9 | `data/real/iaai.json` | `real_stats.py`, `real_gt_scatter.py`, `real_gallery.py` |
| NAFNet width-32, GoPro (Chen et al., ECCV 2022) | Table 1(b), Fig. 10 | `data/real/nafnet_roi/*.png` (outputs cropped to the evaluated box region) | `real_deblur.py` |

Running `real_deblur.py --nafnet ''` leaves NAFNet out (the NAFNet row of the table then shows `--`).

## Re-running them

```bash
python3.11 -m venv baselines/.venv && source baselines/.venv/bin/activate
pip install torch torchvision pillow numpy

# NAFNet: code + GoPro width-32 weights
git clone https://github.com/megvii-research/NAFNet baselines/nafnet
#   download NAFNet-GoPro-width32.pth (links in the NAFNet README, "Results and Pre-trained Models")
#   to baselines/weights/NAFNet-GoPro-width32.pth
python baselines/run_nafnet.py --out outputs/nafnet data/real/captures/20261130/*_r0.jpg

# Image as an IMU: code + SegNeXt weights
git clone https://github.com/jerredchen/image-as-an-imu baselines/iaai
pip install -r baselines/iaai/requirements.txt
#   download the SegNeXt checkpoint (link in the Image-as-an-IMU README) to baselines/weights/segnext_iaai.pth
python baselines/run_iaai.py --calib data/real/captures/blur/calib.json --captures data/real/captures \
    --out outputs/iaai.json data/real/captures/blur/all_motion
```

Then point the experiments at the new outputs: `real_deblur.py --nafnet outputs/nafnet`, and replace
`data/real/iaai.json` (or edit `IAAI_JSON` in `blurtwist/config.py`).
