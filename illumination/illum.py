"""
ECE 253 project - Illumination degradation module (Jingyi He)

Input : BGR photo of an answer sheet (top-down capture)
Output: binary image, ink = 0 (black), paper = 255 (white)

Methods
  - otsu_binarize      : baseline, global Otsu threshold on grayscale
  - sauvola_binarize   : learning-free method, plain Sauvola on grayscale
  - modified_binarize  : learning-free method + our modification
                         (red dropout channel + background normalization)
  - DE-GAN             : learning-based method, see run_degan.py (later)
"""
import cv2
import numpy as np
from skimage.filters import threshold_sauvola

# ---------------------------------------------------------------- sheet crop
# Only used to cut the paper out of the photo so every method sees the same
# region. (Real geometric correction is Ruixin's part.)
SHEET_W, SHEET_H = 1000, 2590          # F-289 card is about 4.25 x 11 in


def order_corners(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()],
                     pts[s.argmax()], pts[d.argmax()]], np.float32)


def _quad_from_mask(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    if rw * rh == 0:
        return None, 0
    rect = area / (rw * rh)                        # 1 = perfect rectangle
    aspect = max(rw, rh) / min(rw, rh)
    target = SHEET_H / SHEET_W
    score = rect * np.exp(-abs(aspect - target) / 0.4) * np.sqrt(area)
    peri = cv2.arcLength(c, True)
    quad = None
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            quad = approx
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(c))
    return quad, score


def crop_sheet(bgr, out_w=SHEET_W, out_h=SHEET_H):
    """Find the paper and warp it upright. Several thresholds are tried and
    the region that looks most like a 4.25 x 11 in rectangle wins, so glare
    on the background or a bright flashlight spot does not break it."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 1000 / max(gray.shape)                 # work on a small copy
    small = cv2.resize(gray, None, fx=scale, fy=scale)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, best_score = None, -1
    # 1) edge based (like a document-scanner app): robust when the
    #    background is lit as well, or a shadow splits the paper
    for lo, hi in ((30, 90), (50, 150), (20, 60)):
        edges = cv2.Canny(blur, lo, hi)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            m = np.zeros_like(blur)
            cv2.drawContours(m, [cv2.convexHull(c)], -1, 255, -1)
            quad, score = _quad_from_mask(m)
            if score > best_score:
                best, best_score = quad, score
    # 2) brightness based: thresholds below Otsu catch paper in deep shadow, above it separate
    # glare on the background; the best-scoring rectangle wins
    cands = np.concatenate([np.linspace(0.35 * otsu_t, otsu_t, 8),
                            np.linspace(otsu_t, np.percentile(blur, 97), 8)[1:]])
    for t in sorted(set(cands.tolist())):
        mask = (blur > t).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        quad, score = _quad_from_mask(mask)
        if score > best_score:
            best, best_score = quad, score
    src = order_corners(np.asarray(best, np.float32) / scale)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                    [0, out_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, M, (out_w, out_h))


# ------------------------------------------------------------------- methods
def otsu_binarize(bgr):
    """Baseline: one global threshold for the whole image."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


def sauvola_binarize(bgr, window=51, k=0.2):
    """Plain adaptive thresholding (Sauvola) on grayscale."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t = threshold_sauvola(gray, window_size=window, k=k)
    return np.where(gray > t, 255, 0).astype(np.uint8)


def estimate_background(channel, bubble_d=25, scale=3, smooth=False):
    """Paper brightness map: closing removes dark marks smaller than kernel.
    smooth=False keeps shadow edges sharp; smoothing the map smears a hard
    shadow edge, and the band next to it is then read as ink (tested on
    synthetic hard shadows: 8-12 false positives with smoothing, 0 without)."""
    ks = int(scale * bubble_d) | 1                     # odd kernel size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(bg, (ks, ks), 0) if smooth else bg


def normalize_illumination(channel, bubble_d=25, scale=3):
    bg = estimate_background(channel, bubble_d, scale).astype(np.float32)
    norm = channel.astype(np.float32) / np.maximum(bg, 1) * 255
    return np.clip(norm, 0, 255).astype(np.uint8)


def modified_binarize(bgr, bubble_d=25, window=51, k=0.2,
                      use_red=True, use_norm=True, ink_floor=0.75):
    """Our modification of adaptive thresholding.
    use_red  : take the R channel so red dropout ink (bubble outlines,
               pink row shading) turns almost white, pencil stays dark
    use_norm : divide by the estimated background to flatten shadows
    ink_floor: after normalization paper is ~255, so a pixel only counts as
               ink if it is also darker than ink_floor*255. This removes the
               faint red residue that Sauvola amplifies on blank paper.
    The flags allow an ablation (with / without each part)."""
    ch = bgr[:, :, 2] if use_red else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if use_norm:
        ch = normalize_illumination(ch, bubble_d)
    t = threshold_sauvola(ch, window_size=window, k=k)
    ink = ch <= t
    if use_norm and ink_floor:
        ink &= ch < ink_floor * 255
    return np.where(ink, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ metrics
def nonuniformity_index(bgr, bubble_d=25):
    """Ratio of brightest to darkest blank-paper brightness (>=1).
    1 = perfectly uniform. Uses robust percentiles of the background map."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = estimate_background(gray, bubble_d, smooth=True).astype(np.float32)
    m = 30                                    # ignore the border of the card
    bg = bg[m:-m, m:-m]
    return float(np.percentile(bg, 98) / max(np.percentile(bg, 2), 1))


# ------------------------------------------------------- synthetic shadows
def add_gradient(bgr, strength=0.6, direction="left"):
    """Oblique lamp: brightness falls linearly to (1-strength)."""
    h, w = bgr.shape[:2]
    ramp = np.linspace(1.0, 1.0 - strength, w if direction in ("left", "right") else h)
    if direction == "right":
        ramp = ramp[::-1]
    g = np.tile(ramp, (h, 1)) if direction in ("left", "right") else np.tile(ramp[:, None], (1, w))
    return np.clip(bgr * g[..., None], 0, 255).astype(np.uint8)


def add_shadow(bgr, strength=0.6, frac=0.5, softness=40, side="bottom"):
    """Hard-ish shadow covering `frac` of the sheet, soft edge in pixels."""
    h, w = bgr.shape[:2]
    mask = np.ones((h, w), np.float32)
    if side == "bottom":
        mask[int(h * (1 - frac)):, :] = 1 - strength
    elif side == "top":
        mask[:int(h * frac), :] = 1 - strength
    elif side == "left":
        mask[:, :int(w * frac)] = 1 - strength
    else:
        mask[:, int(w * (1 - frac)):] = 1 - strength
    if softness:
        mask = cv2.GaussianBlur(mask, (0, 0), softness)
    return np.clip(bgr * mask[..., None], 0, 255).astype(np.uint8)


def add_local_shadow(bgr, strength=0.6, center=(0.3, 0.3), radius=0.2, softness=30):
    """Blob shadow, e.g. a hand. center/radius are fractions of the size."""
    h, w = bgr.shape[:2]
    mask = np.ones((h, w), np.float32)
    cv2.ellipse(mask, (int(center[0] * w), int(center[1] * h)),
                (int(radius * w), int(radius * h * 0.6)), 0, 0, 360,
                1 - strength, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), softness)
    return np.clip(bgr * mask[..., None], 0, 255).astype(np.uint8)


# ---------------------------------------------------------- team interface
def illumination_correct(sheet_bgr, method="ours"):
    """Entry point for the combined pipeline (deblur -> geometric -> this).
    sheet_bgr : COLOR image of the answer sheet, already rectified (upright,
                only the paper). Any size; it is resized to 1000 x 2590,
                the size the parameters were tuned for.
    method    : "ours" (red channel + background normalization + Sauvola),
                "sauvola", or "otsu".
    returns   : binary uint8 image, 1000 x 2590, ink = 0, paper = 255."""
    if sheet_bgr.ndim != 3:
        raise ValueError("needs a color (BGR) image: the red channel is used")
    if sheet_bgr.shape[:2] != (SHEET_H, SHEET_W):
        sheet_bgr = cv2.resize(sheet_bgr, (SHEET_W, SHEET_H), interpolation=cv2.INTER_AREA)
    f = {"ours": modified_binarize, "sauvola": sauvola_binarize, "otsu": otsu_binarize}[method]
    return f(sheet_bgr)
