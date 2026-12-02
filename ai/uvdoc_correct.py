"""Learning-based geometric correction with UVDoc (pretrained, no training).

UVDoc (Verhoeven, Magne, Sorkine-Hornung, SIGGRAPH Asia 2023; MIT-licensed code in
third_party/UVDoc) predicts a coarse 2-D sampling grid: for every position of the flat
output page, where to sample in the input photo. The grid is upsampled and applied to the
high-resolution image.

Variants (they differ in what the network sees):
  raw     whole photo -> network                                  (pure learning-based)
  crop    photo cropped around the sheet -> network
  hybrid  homography pre-rectification with a margin -> network   (network removes the residual bend)
`crop` and `hybrid` get the sheet position from the feature registration in robust.py.

The network's page crop/scale/orientation are not tied to our form, so by default the
output is registered to the blank template with one final homography (same SIFT
registration as the conventional path). register=False returns the raw network output.
"""
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UVDOC = os.path.join(ROOT, "third_party", "UVDoc")
sys.path.insert(0, os.path.join(ROOT, "geometry"))
sys.path.append(UVDOC)

import geom  # noqa: E402
import robust  # noqa: E402
from utils import IMG_SIZE, bilinear_unwarping  # noqa: E402  (third_party/UVDoc)
from model import UVDocnet  # noqa: E402  (third_party/UVDoc)

CKPT = os.path.join(UVDOC, "model", "best_model.pkl")
SRC_LONG = 3200          # long side of the image the grid samples from
CROP_MARGIN = 0.06       # crop variant: margin around the sheet's bounding box (fraction of its long side)
HYBRID_MARGIN = (0.05, 0.02)  # hybrid margin (x, y), fraction of sheet width / height; picked on dev (sweep: 0 and 0.30 fail, 0.05-0.18 work)

_model = None


def load_model():
    global _model
    if _model is None:
        # weights_only=True: refuse arbitrary pickled objects in the downloaded checkpoint
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
        m = UVDocnet(num_filter=32, kernel_size=5)
        m.load_state_dict(ckpt["model_state"])
        _model = m.eval()
    return _model


@torch.no_grad()
def unwarp(bgr, out_size=None):
    """Run UVDoc on a BGR image. out_size = (w, h) of the output; default: input size."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    net_in = cv2.resize(rgb, tuple(IMG_SIZE), interpolation=cv2.INTER_AREA)
    grid, _ = load_model()(torch.from_numpy(net_in.transpose(2, 0, 1)).unsqueeze(0))
    s = min(SRC_LONG / max(rgb.shape[:2]), 1.0)
    src = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    size = out_size or (bgr.shape[1], bgr.shape[0])
    out = bilinear_unwarping(torch.from_numpy(src.transpose(2, 0, 1)).unsqueeze(0), grid[:1], tuple(size))
    out = (out[0].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _crop_to_sheet(bgr, corners):
    x0, y0 = corners.min(0)
    x1, y1 = corners.max(0)
    m = CROP_MARGIN * max(x1 - x0, y1 - y0)
    x0, y0 = max(int(x0 - m), 0), max(int(y0 - m), 0)
    x1, y1 = min(int(x1 + m), bgr.shape[1]), min(int(y1 + m), bgr.shape[0])
    return bgr[y0:y1, x0:x1]


def _pre_rectify(bgr, H_full):
    """Upright, roughly flat sheet with a margin, so bent parts that overflow are not cut off."""
    mx, my = HYBRID_MARGIN[0] * geom.OUT_W, HYBRID_MARGIN[1] * geom.OUT_H
    T = np.array([[1, 0, mx], [0, 1, my], [0, 0, 1.0]])
    w, h = int(geom.OUT_W + 2 * mx), int(geom.OUT_H + 2 * my)
    return robust._warp_from_mid(bgr, T @ H_full, w, h)


def correct_ai(bgr, variant="hybrid", register=True):
    """Returns a Result with .full (1200 x 3106) or None if no output could be produced.
    .registered says whether the final template registration succeeded."""
    if variant == "raw":
        net_input = bgr
    else:
        H, _ = robust.register_by_features(bgr)
        if H is None:
            return None
        if variant == "crop":
            rect = np.float64([[0, 0], [geom.OUT_W - 1, 0], [geom.OUT_W - 1, geom.OUT_H - 1], [0, geom.OUT_H - 1]])
            net_input = _crop_to_sheet(bgr, cv2.perspectiveTransform(rect[None], np.linalg.inv(H))[0])
        elif variant == "hybrid":
            net_input = _pre_rectify(bgr, H)
        else:
            raise ValueError(variant)

    r = geom.Result()
    r.method = "ai-" + variant + ("" if register else "-noreg")
    r.registered = False
    if register:
        # sample the unwarped page generously, then register it to the template
        page = unwarp(net_input, out_size=(1600, int(1600 * geom.SHEET_ASPECT)))
        reg = robust.correct_by_features(page)
        if reg is not None:
            r.full, r.registered = reg.full, True
    if not r.registered:
        r.full = unwarp(net_input, out_size=(geom.OUT_W, geom.OUT_H))
    r.check = robust.self_check(r.full)
    r.ok = r.check["ok"]
    return r
