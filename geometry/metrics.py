"""Annotation-free alignment metrics based on the sheet's printed timing marks.

Every rectified sheet should place the left-edge timing marks (one per bubble row) at
the same pixel positions. Deviation from the cross-image reference (per-mark median)
measures how well the geometric correction aligned the sheet to the common layout:
dy is the row-localisation error (what matters for ROI placement), dx the column shift.
"""
import cv2
import numpy as np

BUBBLE_ROW_PITCH_PX = 46.5  # mark spacing in a 1200-px-wide rectified sheet (~ one bubble row)


def timing_marks(img_bgr, max_x=90):
    """Centroids (x, y) of left-edge timing marks, sorted by y."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    w = img_bgr.shape[1]
    sc = w / 1200.0
    strip = g[:, : int(220 * sc)]
    bw = (strip < 90).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw)
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if 35 * sc <= ww <= 55 * sc and 10 * sc <= hh <= 22 * sc and x < max_x * sc and a > 0.6 * ww * hh:
            out.append(cen[i] / sc)
    out = np.array(sorted(out, key=lambda p: p[1]))
    return out.reshape(-1, 2)


def build_reference(mark_lists):
    """Per-mark median positions over images that detected the modal number of marks."""
    counts = [len(m) for m in mark_lists]
    mode = max(set(counts), key=counts.count)
    good = [m for m in mark_lists if len(m) == mode]
    return np.median(np.stack(good), axis=0), mode, len(good)


def alignment_error(marks, ref, tol=30.0):
    """Match each reference mark to the nearest detected mark. Returns (dx, dy, n_unmatched)."""
    dx, dy, miss = [], [], 0
    for r in ref:
        if len(marks) == 0:
            miss += 1
            continue
        d = np.hypot(*(marks - r).T)
        j = int(np.argmin(d))
        if d[j] > tol:
            miss += 1
            continue
        dx.append(marks[j, 0] - r[0])
        dy.append(marks[j, 1] - r[1])
    return np.array(dx), np.array(dy), miss


# ----------------------------------------------------------------------------
# Whole-sheet alignment via feature displacement between rectified images
# ----------------------------------------------------------------------------
_sift = None


def sift_features(img_bgr, max_kp=6000):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=max_kp)
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kp, des = _sift.detectAndCompute(g, None)
    pts = np.array([k.pt for k in kp], np.float32).reshape(-1, 2)
    return pts, des


def pair_displacement(fa, fb, ratio=0.75, ransac_px=20.0, min_inliers=40):
    """Matched printed features between two rectified sheets. A RANSAC homography only
    *selects* correct matches; the reported displacement is the raw difference in
    position (identity model), i.e. how far the two corrections disagree.
    Returns array of displacement magnitudes (px), or None if too few matches."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(pa) < 10 or len(pb) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m = [a for a, b in bf.knnMatch(da, db, k=2) if a.distance < ratio * b.distance]
    if len(m) < min_inliers:
        return None
    A = pa[[x.queryIdx for x in m]]
    B = pb[[x.trainIdx for x in m]]
    H, inl = cv2.findHomography(A, B, cv2.RANSAC, ransac_px)
    if H is None or inl.sum() < min_inliers:
        return None
    inl = inl.ravel().astype(bool)
    return np.hypot(*(A[inl] - B[inl]).T)


def sheet_alignment_scores(feats):
    """feats: {name: features}. For each image, median over the other images of the
    per-pair median / 90th-percentile displacement. Returns {name: (median, p90, n_pairs)}."""
    names = list(feats)
    med = {a: [] for a in names}
    p90 = {a: [] for a in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = pair_displacement(feats[a], feats[b])
            if d is None:
                continue
            for k in (a, b):
                med[k].append(np.median(d))
                p90[k].append(np.percentile(d, 90))
    return {a: (float(np.median(med[a])) if med[a] else np.nan,
                float(np.median(p90[a])) if p90[a] else np.nan, len(med[a])) for a in names}
