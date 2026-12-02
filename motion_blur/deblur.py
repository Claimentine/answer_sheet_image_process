import os
import sys
import json
import numpy as np
import cv2
from blur import motion_psf
from kernel_estimation import estimate_psf

PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_params.json")


# ---------- Wiener filter ----------

def psf_to_freq(psf, shape):
    """Pad the kernel to the image size, centre it at (0, 0), and take its FFT."""
    big = np.zeros(shape, np.float32)
    kh, kw = psf.shape
    big[:kh, :kw] = psf
    big = np.roll(big, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(big)


def wiener(img, psf, K=0.01):
    """img: float 0-1, (H, W, 3)."""
    p = 2 * max(psf.shape)
    out = np.empty_like(img)
    for ch in range(3):
        g = cv2.copyMakeBorder(img[..., ch], p, p, p, p, cv2.BORDER_REFLECT)
        H = psf_to_freq(psf, g.shape)
        F = np.conj(H) * np.fft.rfft2(g) / (np.abs(H) ** 2 + K)
        out[..., ch] = np.fft.irfft2(F, s=g.shape)[p:-p, p:-p]
    return np.clip(out, 0, 1)


# ---------- Richardson-Lucy ----------

def rl(img, psf, iters=50, save_at=None):
    """img: float 0-1, (H, W, 3).

    Each step: f = f * flip(h) conv (g / (h conv f)).
    save_at: list of iteration counts; if given, returns {count: image}.
    """
    p = 2 * max(psf.shape)
    g = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REFLECT) + 1e-4
    flipped = psf[::-1, ::-1]
    f = np.full_like(g, 0.5)
    saved = {}
    for i in range(1, iters + 1):
        blurred = cv2.filter2D(f, -1, flipped, borderType=cv2.BORDER_REFLECT)   # h conv f
        ratio = g / (blurred + 1e-6)
        f = f * cv2.filter2D(ratio, -1, psf, borderType=cv2.BORDER_REFLECT)     # flip(h) conv ratio
        if save_at and i in save_at:
            saved[i] = np.clip(f[p:-p, p:-p], 0, 1)
    return saved if save_at else np.clip(f[p:-p, p:-p], 0, 1)


# ---------- Restormer ----------

_net = None


def load_restormer(folder="third_party"):
    """Download (once) and load the pre-trained Restormer for motion deblurring."""
    global _net
    if _net is not None:
        return _net
    import urllib.request
    import torch
    os.makedirs(folder, exist_ok=True)
    files = {
        "restormer_arch.py": "https://raw.githubusercontent.com/swz30/Restormer/main/basicsr/models/archs/restormer_arch.py",
        "motion_deblurring.pth": "https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth",
    }
    for name, url in files.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(url, path)
    sys.path.insert(0, folder)
    from restormer_arch import Restormer
    net = Restormer(inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8],
                    num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                    bias=False, LayerNorm_type="WithBias", dual_pixel_task=False)
    net.load_state_dict(torch.load(os.path.join(folder, "motion_deblurring.pth"), map_location="cpu")["params"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _net = net.to(device).eval()
    return _net


def restormer(img, tile=512, overlap=32):
    """img: float 0-1, BGR. The image is split into overlapping tiles to fit in GPU memory."""
    import torch
    net = load_restormer()
    device = next(net.parameters()).device
    rgb = img[..., ::-1].copy()
    H, W, _ = rgb.shape
    out = np.zeros_like(rgb)
    weight = np.zeros((H, W, 1), np.float32)
    step = tile - 2 * overlap
    ys = sorted(set(list(range(0, max(H - tile, 0) + 1, step)) + [max(H - tile, 0)]))
    xs = sorted(set(list(range(0, max(W - tile, 0) + 1, step)) + [max(W - tile, 0)]))

    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch = rgb[y:y + tile, x:x + tile]
                ph, pw = patch.shape[:2]
                PH, PW = -(-ph // 8) * 8, -(-pw // 8) * 8          # size must be a multiple of 8
                patch = np.pad(patch, ((0, PH - ph), (0, PW - pw), (0, 0)), mode="reflect")
                t = torch.from_numpy(patch).permute(2, 0, 1)[None].to(device)
                res = net(t)[0].permute(1, 2, 0).float().cpu().numpy()[:ph, :pw]

                wy = np.minimum(np.arange(ph) + 1, np.arange(ph)[::-1] + 1)
                wx = np.minimum(np.arange(pw) + 1, np.arange(pw)[::-1] + 1)
                w = np.minimum(np.minimum.outer(wy, wx), overlap).astype(np.float32)[..., None]
                out[y:y + ph, x:x + pw] += res * w
                weight[y:y + ph, x:x + pw] += w

    return np.clip(out / np.maximum(weight, 1e-6), 0, 1)[..., ::-1].copy()


# ---------- Parameters tuned per blur length ----------

def tuned_params(length):
    """(K, iterations) tuned for the closest blur length. Falls back to (0.01, 50)."""
    if not os.path.exists(PARAMS_FILE):
        return 0.01, 50
    table = json.load(open(PARAMS_FILE))
    closest = min(table, key=lambda L: abs(float(L) - length))
    return table[closest]["K"], table[closest]["iters"]


# ---------- One function for the whole pipeline ----------

def deblur_photo(photo, method="wiener", psf=None):
    """Deblur a photo.

    photo:  uint8 BGR image, as read by cv2.imread
    method: "wiener", "rl" or "restormer"
    psf:    blur kernel; if None, it is estimated from the photo
    Returns a uint8 BGR image of the same size.
    """
    img = photo.astype(np.float32) / 255

    if method == "restormer":
        out = restormer(img)
    else:
        if psf is None:
            length, angle = estimate_psf(photo)
            psf = motion_psf(length, angle)
        else:
            length = max(psf.shape)
        K, iters = tuned_params(length)
        out = wiener(img, psf, K) if method == "wiener" else rl(img, psf, iters)

    return (out * 255).round().astype(np.uint8)
