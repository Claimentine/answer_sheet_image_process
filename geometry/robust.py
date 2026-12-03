"""Background-robust geometric correction (v2).

geom.py (v1: brightness segmentation -> corners -> homography) assumes the desk is much
darker than the paper. On wood grain with glare, or a white board, that assumption fails,
and v1 still reports success. v2 therefore

  1. runs v1 unchanged,
  2. *verifies* the result against the known form layout (self_check), and
  3. only if the check fails, locates the sheet by registering SIFT features of the photo
     to the blank-form template. This needs neither a contrasting background nor the
     clipped corner, and it fixes the orientation at the same time.

Both paths output the same 1200 x 3106 frame, so the bubble reader is unaffected. Both
are single homographies: neither removes non-rigid paper bending.
"""
import os

import cv2
import numpy as np

import geom
import metrics

ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "blank_template.png")

# self-check thresholds (chosen on the dev split only)
MIN_MARKS = 55       # of 61 left-edge timing marks
MAX_MARKS = 61       # the form only has 61: more means spurious detections, i.e. a bad alignment
MIN_LAYOUT_NCC = 0.35  # correlation of the printed (red) layer with the blank template

# feature registration
FEAT_WORK_LONG = 2400
FEAT_TEMPLATE_W = 800
RATIO = 0.8
RANSAC_PX = 6.0      # in output-frame pixels
MIN_INLIERS = 60
MIN_INLIERS_ONE_TO_ONE = 40  # fallback with unique template points

_cache = {}


def _redness_small(img):
    r = np.clip(img[:, :, 2].astype(np.int16) - img[:, :, 1].astype(np.int16), 0, 255).astype(np.uint8)
    r = cv2.resize(r, (300, int(round(300 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(r, (0, 0), 1.0)


def _template():
    if "img" not in _cache:
        img = cv2.imread(ASSET)
        if img is None:
            raise FileNotFoundError(ASSET)
        _cache["img"] = img
        _cache["red"] = _redness_small(img)
        s = FEAT_TEMPLATE_W / img.shape[1]
        g = cv2.resize(img[:, :, 1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)
        kp, des = sift.detectAndCompute(g, None)
        _cache["pts"] = np.float32([k.pt for k in kp]) / s  # output-frame coordinates
        _cache["des"] = des
        _cache["sift"] = sift
    return _cache


def self_check(rect):
    """Does a rectified image look like the form in its canonical pose? No ground truth needed."""
    t = _template()
    marks = len(metrics.timing_marks(rect))
    a, b = _redness_small(rect), t["red"]
    pad = 4  # tolerate a few pixels of residual shift
    res = cv2.matchTemplate(a, b[pad:-pad, pad:-pad], cv2.TM_CCOEFF_NORMED)
    ncc = float(res.max())
    return dict(marks=marks, ncc=round(ncc, 3), ok=bool(MIN_MARKS <= marks <= MAX_MARKS and ncc >= MIN_LAYOUT_NCC))


def register_by_features(bgr):
    """Homography full-res photo -> output frame from SIFT matches to the blank template.
    Returns (H_full, n_inliers) or (None, n_inliers)."""
    t = _template()
    work, S = geom.to_work(bgr, FEAT_WORK_LONG)
    kp, des = t["sift"].detectAndCompute(work[:, :, 1], None)
    if des is None or len(kp) < MIN_INLIERS:
        return None, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, t["des"], k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return None, 0
    def fit(matches):
        A = np.float32([kp[m.queryIdx].pt for m in matches])
        B = t["pts"][[m.trainIdx for m in matches]]
        cv2.setRNGSeed(0)
        H, inl = cv2.findHomography(A, B, cv2.USAC_MAGSAC, RANSAC_PX, maxIters=20000, confidence=0.999)
        return (None, 0) if H is None else (H @ S, int(inl.sum()))

    H, n = fit(good)
    if n >= MIN_INLIERS and _plausible(H, bgr.shape):
        return H, n
    # Many photo features may match the same template point (the form repeats itself); RANSAC can
    # then prefer a degenerate fit that squeezes the sheet into a point. Retry one-to-one.
    best = {}
    for m in sorted(good, key=lambda m: m.distance):
        best.setdefault(tuple(np.round(t["pts"][m.trainIdx]).astype(int)), m)
    if len(best) >= MIN_INLIERS_ONE_TO_ONE:
        H, n = fit(list(best.values()))
        if n >= MIN_INLIERS_ONE_TO_ONE and _plausible(H, bgr.shape):
            return H, n
    return None, n


def _plausible(H, shape):
    """Could this homography be a photo of the sheet? The sheet outline mapped back into the photo
    must be a convex, unmirrored quadrilateral of reasonable size with similar opposite sides."""
    if np.linalg.matrix_rank(H) < 3:
        return False
    rect = np.float64([[0, 0], [geom.OUT_W - 1, 0], [geom.OUT_W - 1, geom.OUT_H - 1], [0, geom.OUT_H - 1]])
    q = cv2.perspectiveTransform(rect[None], np.linalg.inv(H))[0]
    edges = np.roll(q, -1, axis=0) - q
    nxt = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))
    side = np.linalg.norm(edges, axis=1)
    if not (np.all(turns > 0) and 0.05 < area / (shape[0] * shape[1]) < 1.5):
        return False
    return max(side[0], side[2]) < 3 * min(side[0], side[2]) and max(side[1], side[3]) < 3 * min(side[1], side[3])


def _warp_from_mid(bgr, H_full, out_w, out_h):
    s = min(geom.MID_LONG / max(bgr.shape[:2]), 1.0)
    mid = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    H_mid = H_full @ np.linalg.inv(np.diag([s, s, 1.0]))
    return cv2.warpPerspective(mid, H_mid, (out_w, out_h), flags=cv2.INTER_CUBIC)


def correct_by_features(bgr):
    H, n = register_by_features(bgr)
    if H is None:
        return None
    r = geom.Result()
    r.full = _warp_from_mid(bgr, H, geom.OUT_W, geom.OUT_H)
    r.H_full = H
    rect = np.float64([[0, 0], [geom.OUT_W - 1, 0], [geom.OUT_W - 1, geom.OUT_H - 1], [0, geom.OUT_H - 1]])
    r.corners = cv2.perspectiveTransform(rect[None], np.linalg.inv(H))[0]
    r.inliers = n
    r.method = "features"
    r.check = self_check(r.full)
    r.ok = r.check["ok"]
    return r


def correct_by_contour(bgr):
    """v1 (unchanged) plus the self-check."""
    try:
        r = geom.correct_geometry(bgr)
    except (RuntimeError, cv2.error, ValueError, np.linalg.LinAlgError):
        return None
    if r is None:
        return None
    r.method = "contour"
    r.check = self_check(r.full)
    r.ok = r.check["ok"]
    return r


def correct_geometry_v2(bgr):
    """Contour pipeline first; feature registration only when the self-check rejects it.
    The returned object has .ok = False when neither result passes (never a silent success).
    Returns None only if no candidate could be produced at all."""
    a = correct_by_contour(bgr)
    if a is not None and a.ok:
        return a
    b = correct_by_features(bgr)
    if b is not None and b.ok:
        return b
    cands = [c for c in (a, b) if c is not None]
    if not cands:
        return None
    return max(cands, key=lambda c: (c.check["ncc"], c.check["marks"]))
