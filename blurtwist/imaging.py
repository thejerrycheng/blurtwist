"""Image utilities for the real-photo applications: display transform, quality metrics, warping, reference matching,
and the HDR+-style tile alignment used as the burst baseline.

Images are float arrays in (approximately) linear light, JPEG ** 2.2 (blurtwist.real.load_linear); metrics are computed
on the display-referred values tm(x) = x ** (1/2.2), so PSNR values are comparable only within one experiment.
"""
from pathlib import Path

import cv2
import numpy as np

from blurtwist.real import WW


def tm(x):
    """Linear -> display (gamma 2.2), clipped to [0, 1]."""
    return np.clip(x, 0, 1) ** (1 / 2.2)


def ssim(a, b):
    """Mean SSIM of the display-referred luminance (Gaussian window, sigma 1.5)."""
    x, y = tm(a).mean(-1), tm(b).mean(-1)
    G = lambda z: cv2.GaussianBlur(z, (0, 0), 1.5)  # noqa: E731
    mx, my = G(x), G(y)
    vx, vy, cxy = G(x * x) - mx * mx, G(y * y) - my * my, G(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean((2 * mx * my + c1) * (2 * cxy + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))))


def psnr(a, b, mask=None):
    """PSNR (dB) of the display-referred images, optionally over a pixel mask."""
    e = (tm(a) - tm(b)) ** 2
    return float(-10 * np.log10(np.mean(e[mask] if mask is not None else e)))


def warp(img, sx, sy):
    """img sampled at (sx, sy) [pixel coordinates], bilinear, replicated border."""
    return cv2.remap(img.astype(np.float32), sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def tone_to(x, ref):
    """x mapped per channel by a gain and an offset (least squares, display domain) onto ref: the two frames differ in
    ISO and went through the camera's tone curve separately."""
    out = np.empty_like(x)
    for c in range(3):
        a, b = tm(x[..., c]).ravel(), tm(ref[..., c]).ravel()
        g, o = np.polyfit(a, b, 1)
        out[..., c] = np.clip(g * tm(x[..., c]) + o, 0, 1) ** 2.2
    return out


def roi_ref(S, B, roi):
    """The sharp frame's region `roi`, shifted onto the blurred frame's region and tone-matched to it. Blur keeps a
    region's mean and low frequencies, so matching the reference to the blurred frame favours no result."""
    y0, x0, h, w = roi
    m = 24                                                   # search margin for the shift
    big = S[y0 - m:y0 + h + m, x0 - m:x0 + w + m]
    g = lambda x: cv2.GaussianBlur(tm(x).mean(-1).astype(np.float32), (0, 0), 3.0)  # noqa: E731
    res = cv2.matchTemplate(g(big), g(B[y0:y0 + h, x0:x0 + w])[m:-m, m:-m], cv2.TM_CCOEFF_NORMED)
    _, score, _, (ix, iy) = cv2.minMaxLoc(res)
    dx, dy = ix - 2 * m, iy - 2 * m                           # the template (the photo region minus an m-px rim) starts 2m into `big` (which starts m before the region) at zero shift
    ref = S[y0 + dy:y0 + dy + h, x0 + dx:x0 + dx + w]
    return tone_to(ref, B[y0:y0 + h, x0:x0 + w]), (int(dx), int(dy)), float(score)


def find_photo(caps: Path, tag: str, after: Path = None):
    """Newest photo tagged `tag`, or, with `after`, the first one taken after that photo (same day: names start HHMMSS)."""
    hits = sorted(caps.glob(f"2*/*_{tag}.jpg"))
    if after is not None:
        hits = [h for h in hits if (h.parent.name, h.name) > (after.parent.name, after.name)][:1]
    return hits[-1] if hits else None


def scene_change_one(caps, cal, f, roi):
    """Fraction of the evaluated region (plus a 60 px margin) that differs between this sharp reference and the
    calibration photo, both at rest at the centre pose: a person or object moved there. 4x-reduced, blurred, gain-matched."""
    y0, x0, h, w = roi
    def small(g):
        im = cv2.imread(str(g), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (WW, round(im.shape[0] * WW / im.shape[1])), interpolation=cv2.INTER_AREA)
        im = im[max(y0 - 60, 0):y0 + h + 60, max(x0 - 60, 0):x0 + w + 60]
        im = cv2.GaussianBlur(cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 1.5)
        return im / max(float(np.median(im)), 1e-3)
    c = Path(cal["centre_jpg"]); c = c if c.exists() else caps / c.parent.name / c.name
    return float((np.abs(small(f) - small(c)) > 0.25).mean())


def tile_align(ref, img, y0, x0, ch, cw, dx0, dy0, tile=128, search=24):
    """HDR+-style alignment (Hasinoff et al. 2016) of the region: start from the region's global shift, then one shift per
    tile (half-overlapping, `tile` px) by normalised cross-correlation within +-search px, bilinearly interpolated
    between tile centres. Returns sampling coordinates of `img` for every reference pixel of the region."""
    g = lambda x: cv2.GaussianBlur(tm(x).mean(-1).astype(np.float32), (0, 0), 1.5)  # noqa: E731
    R = g(ref)
    ys, xs = list(range(0, ch - tile + 1, tile // 2)), list(range(0, cw - tile + 1, tile // 2))
    oy, ox = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
    for i, ty in enumerate(ys):
        for j, tx in enumerate(xs):
            a0, b0 = y0 + ty + dy0 - search, x0 + tx + dx0 - search
            win = img[max(a0, 0):a0 + tile + 2 * search, max(b0, 0):b0 + tile + 2 * search]
            if win.shape[0] < tile + 2 * search or win.shape[1] < tile + 2 * search:
                continue
            res = cv2.matchTemplate(g(win), R[ty:ty + tile, tx:tx + tile], cv2.TM_CCOEFF_NORMED)
            _, _, _, (ix, iy) = cv2.minMaxLoc(res)
            oy[i, j], ox[i, j] = iy - search, ix - search
    cy = (np.arange(ch) - tile / 2) / (tile / 2); cx = (np.arange(cw) - tile / 2) / (tile / 2)
    gy, gx = np.meshgrid(np.clip(cy, 0, len(ys) - 1), np.clip(cx, 0, len(xs) - 1), indexing="ij")
    fy = cv2.remap(oy.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fx = cv2.remap(ox.astype(np.float32), gx.astype(np.float32), gy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[y0:y0 + ch, x0:x0 + cw].astype(np.float64)
    return xx + dx0 + fx, yy + dy0 + fy
