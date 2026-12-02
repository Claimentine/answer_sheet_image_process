"""Conventional geometric correction for photographed answer sheets.

Pipeline (proposal Sec. 5.2):
  1. segment the sheet (bright paper vs. dark desk)
  2. Hough-transform coarse rotation estimate
  3. contour -> 4 corners (robust edge-line fitting; the sheet has one clipped corner)
  4. homography -> fronto-parallel rectangle

All geometry is expressed as 3x3 matrices acting on *full-resolution* pixel
coordinates so that the final warp is a single resampling step.
"""
import glob
import os

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

WORK_LONG = 1600  # long side of the working image used for detection


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def list_images(folder):
    """HEIC files in `folder`, skipping the byte-identical '(1)' duplicates."""
    return [f for f in sorted(glob.glob(os.path.join(folder, "*.HEIC"))) if "(1)" not in f]


def load_image(path):
    """Return (BGR uint8 image, focal length in px or None)."""
    im = Image.open(path)
    f35 = None
    try:
        exif = im.getexif().get_ifd(0x8769)  # Exif sub-IFD
        f35 = exif.get(0xA405)  # FocalLengthIn35mmFilm
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    focal_px = None
    if f35:
        # 35 mm equivalent: 43.27 mm diagonal <-> image diagonal in px
        focal_px = float(f35) / 43.27 * float(np.hypot(*bgr.shape[:2]))
    return bgr, focal_px


def to_work(bgr, long_side=WORK_LONG):
    """Down-scale to the working size. Returns (image, S) with S: full -> work."""
    s = long_side / max(bgr.shape[:2])
    s = min(s, 1.0)
    work = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    S = np.diag([s, s, 1.0])
    return work, S


# ----------------------------------------------------------------------------
# 1. segmentation
# ----------------------------------------------------------------------------
def sheet_mask(bgr, valid=None):
    """Binary mask of the paper. Uses max(R,G,B) so red print stays bright.

    `valid` (uint8 0/1) marks real pixels when the image carries padding from a
    rotation; the Otsu threshold is computed on valid pixels only so the black
    padding does not drag it below the desk brightness."""
    v = bgr.max(axis=2)
    v = cv2.GaussianBlur(v, (0, 0), 2.0)
    if valid is None:
        t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        vv = cv2.erode(valid, np.ones((7, 7), np.uint8)).astype(bool)
        t, _ = cv2.threshold(v[vv].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (v > t).astype(np.uint8)
    if valid is not None:
        m &= cv2.erode(valid, np.ones((7, 7), np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        raise RuntimeError("no sheet found")
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    # fill holes (pencil marks, black timing dashes near the edge)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)
    # light opening removes thin bridges to the background
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return filled


# ----------------------------------------------------------------------------
# 2. Hough coarse rotation
# ----------------------------------------------------------------------------
def hough_rotation_angle(bgr, mask):
    """Dominant in-plane orientation of the sheet's line structure.

    Canny edges inside the (eroded) sheet mask -> standard Hough transform ->
    vote-weighted histogram of line angles folded modulo 90 deg (the sheet is
    built from orthogonal rows/columns). Returns the angle (deg, in (-45, 45])
    by which structure lines deviate from the nearest image axis.
    """
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    edges = cv2.Canny(g, 40, 120)
    inner = cv2.erode(mask, np.ones((25, 25), np.uint8))
    edges = edges * inner
    step = 0.25  # deg
    min_votes = int(0.08 * max(bgr.shape[:2]))
    lines = cv2.HoughLinesWithAccumulator(edges, 1, np.deg2rad(step), min_votes)
    if lines is None:
        return 0.0, 0
    lines = np.asarray(lines).reshape(-1, 3)  # (rho, theta, votes)
    th = np.rad2deg(lines[:, 1])  # normal angle in [0, 180)
    votes = lines[:, 2]
    # Orientation profile: strongest line at each normal angle (non-maximum suppression in rho).
    nb = int(round(180 / step))
    V = np.zeros(nb)
    idx = np.round(th / step).astype(int) % nb
    np.maximum.at(V, idx, votes)
    # line direction = normal - 90 deg; fold modulo 90 deg (orthogonal sheet structure)
    q = nb // 2
    S = V[:q] + V[q:]  # bins now cover normal angle theta mod 90 in [0, 90)
    S = np.convolve(np.r_[S[-4:], S, S[:4]], np.ones(5) / 5, mode="same")[4:-4]
    peak = int(np.argmax(S))
    # refine: vote-weighted centroid within +/- 1 deg of the peak (circular)
    offs = np.arange(-4, 5)
    w = S[(peak + offs) % q]
    ang = (peak + (offs * w).sum() / w.sum()) * step  # normal angle mod 90 in [0, 90)
    d = (ang + 45.0) % 90.0 - 45.0  # line direction angle (== normal - 90 mod 90), in (-45, 45]
    return float(d), int(S[peak])


def rotation_matrix(angle_deg, shape):
    """Rotate the image content by `angle_deg` (CCW positive) about its centre,
    keeping the full canvas (expanded). Returns 3x3 M and the new (w, h)."""
    h, w = shape[:2]
    c = (w / 2.0, h / 2.0)
    R = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    cos, sin = abs(R[0, 0]), abs(R[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    R[0, 2] += nw / 2.0 - c[0]
    R[1, 2] += nh / 2.0 - c[1]
    M = np.vstack([R, [0, 0, 1]])
    return M, (nw, nh)


# ----------------------------------------------------------------------------
# 3. corners
# ----------------------------------------------------------------------------
def _quad_from_hull(cnt):
    """Coarse 4-vertex approximation of the convex hull (clockwise in image coords)."""
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.004, 0.12, 120):
        poly = cv2.approxPolyDP(hull, eps * peri, True)[:, 0, :]
        if len(poly) <= 4:
            quad = poly.astype(np.float64)
            break
    if quad is None or len(quad) != 4:
        return None
    area = 0.5 * np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - np.roll(quad[:, 0], -1) * quad[:, 1])
    return quad if area > 0 else quad[::-1]


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t


def _fit_line(pts, inlier_px=6.0, iters=3):
    """Huber line fit followed by loose inlier-only refits. The inlier band must stay wider than
    the paper edge's own waviness/curl, otherwise the fit collapses onto a sub-segment."""
    sel = pts
    for _ in range(iters):
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        p0, dv = np.array([x0, y0]), np.array([vx, vy])
        r = np.abs((pts - p0) @ np.array([-dv[1], dv[0]]))
        new = pts[r < inlier_px]
        if len(new) < 20:
            break
        sel = new
    return p0, dv


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([d1, -d2]).T
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def find_corners(mask):
    """Locate the four corners of the sheet.

    Returns dict(TL, TR, BR, BL, quality) or None. The sheet has one clipped corner,
    so its outline is a pentagon. The four main edges are line-fitted robustly on the
    raw contour (starting from a coarse hull quadrilateral) and intersected; the
    clipped corner is recovered as the intersection of the two edges meeting there.
    The clipped corner is the one with the least mask around it and defines BR,
    which resolves the 90/180 deg orientation ambiguity.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)
    quad = _quad_from_hull(cnt)
    if quad is None:
        return None
    dim = max(mask.shape)
    for tol in (0.05 * dim, 0.025 * dim, 0.012 * dim):
        lines = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            d, t = _seg_dist(pts, a, b)
            keep = (d < tol) & (t > 0.12) & (t < 0.88)
            for j in range(4):
                if j != i:
                    d2, _ = _seg_dist(pts, quad[j], quad[(j + 1) % 4])
                    keep &= d <= d2
            if keep.sum() < 30:
                return None
            lines.append(_fit_line(pts[keep]))
        try:
            quad = np.array([_intersect(lines[i - 1], lines[i]) for i in range(4)])  # vertex i = edge(i-1) ^ edge(i)
        except np.linalg.LinAlgError:
            return None
    # quad is clockwise: vertex i lies between edge i-1 and edge i. Find the clipped corner:
    # sample the mask inside a small triangle hugging each corner (legs scale with the sheet).
    # A real corner is ~all paper; the clipped corner is ~all background.
    side = min(np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4))
    leg = 0.045 * side
    ab = [(a, b_) for a in np.linspace(0.15, 0.8, 6) for b_ in np.linspace(0.15, 0.8, 6) if a + b_ <= 0.9]
    fill = []
    for i, q in enumerate(quad):
        u = quad[(i + 1) % 4] - q; u /= np.linalg.norm(u)
        v = quad[i - 1] - q; v /= np.linalg.norm(v)
        P = np.array([q + leg * (a * u + b_ * v) for a, b_ in ab])
        xi = np.clip(np.round(P[:, 0]).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip(np.round(P[:, 1]).astype(int), 0, mask.shape[0] - 1)
        fill.append(float(mask[yi, xi].mean()))
    fill = np.array(fill)
    ci = int(np.argmin(fill))
    ranked = np.sort(fill)
    quality = float(ranked[0] / max(ranked[1], 1e-6))  # ~0: the clipped corner is clearly emptier than the others
    # clockwise from the clipped corner: BR, BL, TL, TR
    BR, BL, TL, TR = [quad[(ci + k) % 4] for k in range(4)]
    return {"TL": TL, "TR": TR, "BR": BR, "BL": BL, "quality": quality, "fill": fill, "chamfer": True}


def corners_array(c):
    return np.array([c["TL"], c["TR"], c["BR"], c["BL"]], dtype=np.float64)


# ----------------------------------------------------------------------------
# 4. full pipeline
# ----------------------------------------------------------------------------
SHEET_ASPECT = 11.0 / 4.25  # height / width of a ParScore form (measured 2.58-2.60 from homographies)
OUT_W = 1200
OUT_H = int(round(OUT_W * SHEET_ASPECT))
MID_LONG = 3200  # long side of the intermediate image the final warp samples from


def _apply(M, pts):
    p = np.c_[pts, np.ones(len(pts))] @ M.T
    return p[:, :2] / p[:, 2:3]


class Result:
    pass


def correct_geometry(bgr, out_w=OUT_W, aspect=SHEET_ASPECT):
    """Run the conventional pipeline on a full-resolution BGR image.

    Returns an object with:
      rot_only : sheet after Hough rotation only (rigid, no perspective), out_w x out_h
      full     : Hough rotation + corner detection + homography, out_w x out_h
      angle    : Hough angle estimate (deg) (deviation of lines from nearest axis)
      corners  : 4x4 corners (TL,TR,BR,BL) in full-res image coordinates
      H_full   : 3x3, full-res image coords -> `full` output coords
    or None if the sheet could not be located.
    """
    out_h = int(round(out_w * aspect))
    work, S = to_work(bgr)
    mask0 = sheet_mask(work)

    # --- stage 1: Hough coarse rotation -----------------------------------
    d, nv = hough_rotation_angle(work, mask0)
    M1, (nw, nh) = rotation_matrix(d, work.shape)
    rot = cv2.warpAffine(work, M1[:2], (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

    # --- stage 2: corners on the rotated image ----------------------------
    valid = cv2.warpAffine(np.ones(work.shape[:2], np.uint8), M1[:2], (nw, nh), flags=cv2.INTER_NEAREST)
    mask1 = sheet_mask(rot, valid)
    c = find_corners(mask1)
    if c is None or not c.get("chamfer"):
        return None
    Pr = corners_array(c)  # corners in rotated-work coords
    Pw = _apply(np.linalg.inv(M1), Pr)  # corners in (un-rotated) work coords
    P_full = _apply(np.linalg.inv(S), Pw)

    # mid-resolution source for the final resampling
    s_mid = min(MID_LONG / max(bgr.shape[:2]), 1.0)
    S_mid = np.diag([s_mid, s_mid, 1.0])
    mid = cv2.resize(bgr, None, fx=s_mid, fy=s_mid, interpolation=cv2.INTER_AREA)
    P_mid = _apply(S_mid, P_full)

    # --- full: homography to the fronto-parallel rectangle ---------------------
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    H_mid = cv2.getPerspectiveTransform(P_mid.astype(np.float32), dst)
    full = cv2.warpPerspective(mid, H_mid, (out_w, out_h), flags=cv2.INTER_CUBIC)

    # --- rotation only: rigid rotation to upright + crop to the quad's bbox ----
    v = P_mid[3] - P_mid[0]  # TL -> BL, should point "down" (+90 deg in y-down coords)
    ang_left = np.degrees(np.arctan2(v[1], v[0]))
    # CCW-positive angle that makes the left edge vertical; the Hough estimate supplies the
    # fine part and the sheet's corner labelling resolves its 90-degree ambiguity (k)
    k = round(((ang_left - 90.0) - d) / 90.0)
    rot_total = d + 90.0 * k
    Mr, (rw, rh) = rotation_matrix(rot_total, mid.shape)
    Q = _apply(Mr, P_mid)
    x0, y0 = Q[:, 0].min(), Q[:, 1].min()
    x1, y1 = Q[:, 0].max(), Q[:, 1].max()
    sx, sy = out_w / (x1 - x0), out_h / (y1 - y0)
    Mc = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1.0]])
    rot_only = cv2.warpPerspective(mid, Mc @ Mr, (out_w, out_h), flags=cv2.INTER_CUBIC)

    r = Result()
    r.rot_only, r.full = rot_only, full
    r.H_rot = Mc @ Mr @ S_mid  # full-res image coords -> rot_only output coords
    r.angle, r.hough_votes = d, nv
    r.corners = P_full
    r.H_full = H_mid @ S_mid
    r.aspect_raw = None
    return r
