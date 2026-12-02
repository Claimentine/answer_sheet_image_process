"""Minimal OMR reader for checking binarization (Ruixin's system is the
official one). Rows come from the timing marks on the left edge, bubble
columns from the F-289-PAR-L layout in the 1000 x 2590 warped sheet."""
import cv2
import numpy as np

COLS = {0: [150, 192, 231, 269, 310],      # questions 1-50,  A..E
        1: [430, 470, 513, 551, 589]}      # questions 51-100
BOX_W, BOX_H = 26, 18


def row_centers(binary, n_rows=50):
    strip = (binary[:, :90] == 0).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(strip)
    # timing marks are short wide bars (about 40 x 17 px); this drops the
    # thin dark strips that appear along the paper edge in some photos
    ys = sorted(cen[i, 1] for i in range(1, n)
                if st[i, 4] > 80 and st[i, 2] >= 20 and st[i, 3] <= 35 and st[i, 2] > st[i, 3])
    return ys[-n_rows:]                    # answer rows are the last 50 marks


import os
_REF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layout_ref.npz")
_REF = np.load(_REF_PATH) if os.path.exists(_REF_PATH) else None


def red_mask(bgr):
    """Red dropout print (bubble brackets, letters), independent of brightness."""
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    return ((r - g) / np.maximum(r, 1) > 0.4) & (r > 40)


RS = 0.5          # registration works at half resolution


def _red_img(bgr):
    m = red_mask(bgr).astype(np.float32)
    m = cv2.resize(m, None, fx=RS, fy=RS, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(m, (0, 0), 2)


def ref_centers():
    """Bubble centres (100 x 5 x 2, x/y) in the reference photo."""
    rows = _REF["rows"]; c = np.zeros((100, 5, 2), np.float32)
    for b, xs in COLS.items():
        for r, y in enumerate(rows):
            for j, x in enumerate(xs):
                c[b * 50 + r, j] = (x + _REF["dx%d" % b], y)
    return c


def locate(bgr, binary=None):
    """Register the red print of this sheet to the clean reference photo
    (ECC, homography) and map the reference bubble centres into this image.
    The red dropout print is the same on every sheet whatever is filled in,
    so this corrects small rotation, shift, scale and perspective left after
    cropping. Returns a 100 x 5 x 2 array of bubble centres."""
    ref = _REF["redimg"]; img = _red_img(bgr)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    S = np.diag([RS, RS, 1]).astype(np.float32)
    pts = ref_centers().reshape(-1, 1, 2)
    Wt = np.eye(2, 3, dtype=np.float32)
    try:
        _, Wt = cv2.findTransformECC(ref, img, Wt, cv2.MOTION_TRANSLATION, crit, None, 5)
    except cv2.error:
        pass
    def grid(W):
        if W.shape[0] == 2:
            W = np.vstack([W, [0, 0, 1]]).astype(np.float32)
        H = np.linalg.inv(S) @ W @ S                      # reference -> image
        return cv2.perspectiveTransform(pts, H).reshape(100, 5, 2)
    def ecc(W, mode, mask=None):
        try:
            return cv2.findTransformECC(ref, img, W.copy(), mode, crit, mask, 5)
        except cv2.error:
            return None
    cands = []
    # 1) global fit on the whole sheet (no ambiguity between rows)
    Wa = np.eye(2, 3, dtype=np.float32); Wa[:] = Wt
    ra = ecc(Wa, cv2.MOTION_AFFINE)
    if ra:
        cands.append((ra[0], grid(ra[1])))
        Wh = np.vstack([ra[1], [0, 0, 1]]).astype(np.float32)
    else:
        Wh = np.eye(3, dtype=np.float32); Wh[:2] = Wt
    rh = ecc(Wh, cv2.MOTION_HOMOGRAPHY)
    if rh:
        cands.append((rh[0], grid(rh[1])))
        # 2) local refinement on the answer area only, accepted if small
        rr = _REF["rows"]; mask = np.zeros_like(ref, np.uint8)
        mask[int((rr[0] - 40) * RS):int((rr[-1] + 40) * RS), :int(660 * RS)] = 255
        rf = ecc(rh[1], cv2.MOTION_HOMOGRAPHY, mask)
        if rf:
            g0, g1 = grid(rh[1]), grid(rf[1])
            if np.abs(g1 - g0).max() < 12:
                cands.append((rh[0] + 1e-6, g1))          # same global score, refined
    binary = illum_bin(bgr) if binary is None else binary
    rows = np.array(row_centers(binary), float)
    if len(rows) == 50:
        cands.append((-1.0, fixed_grid(rows)))
    if not cands:
        return fixed_grid(rows)
    # choose the grid whose boxes sit best on the printed bubbles: red
    # letters inside boxes, measured on the full-resolution red mask
    red = red_mask(bgr)
    def fit(c):
        tot = 0
        for (x, y) in c.reshape(-1, 2):
            tot += red[int(y) - 7:int(y) + 8, int(x) - 9:int(x) + 10].sum()
        return tot
    return max(cands, key=lambda c: fit(c[1]))[1]


def fixed_grid(rows):
    cen = np.zeros((100, 5, 2))
    for c, xs in COLS.items():
        for r, y in enumerate(rows):
            for j, x in enumerate(xs):
                cen[c * 50 + r, j] = (x, y)
    return cen


def build_reference(bgr, out):
    """Save the red print and bubble grid of a clean, well aligned photo."""
    rows = np.array(row_centers(illum_bin(bgr)), float)
    np.savez(out, redimg=_red_img(bgr), rows=rows, dx0=0.0, dx1=0.0)


def illum_bin(bgr):
    import illum
    return illum.modified_binarize(bgr)


def fill_ratios(binary, rows=None):
    """Returns a 100 x 5 array: fraction of ink pixels inside each bubble.
    rows: list of row centres (fixed columns), or the 100x5x2 centres from locate()."""
    rows = rows if rows is not None else row_centers(binary)
    if isinstance(rows, np.ndarray) and rows.ndim == 3:
        cen = rows
    else:
        cen = np.zeros((100, 5, 2))
        for c, xs in COLS.items():
            for r, y in enumerate(rows):
                for j, x in enumerate(xs):
                    cen[c * 50 + r, j] = (x, y)
    out = np.zeros((100, 5))
    for q in range(100):
        for j in range(5):
            x, y = cen[q, j]
            box = binary[int(y - BOX_H / 2):int(y + BOX_H / 2),
                         int(x - BOX_W / 2):int(x + BOX_W / 2)]
            out[q, j] = (box == 0).mean() if box.size else 0
    return out


def decide(ratios, filled=0.45, ambiguous=0.15):
    """Per question: the letter, '' for blank, '?' if unclear."""
    ans = []
    for q in ratios:
        on = np.where(q >= filled)[0]
        mid = np.where((q >= ambiguous) & (q < filled))[0]
        if len(on) == 1 and len(mid) == 0:
            ans.append("ABCDE"[on[0]])
        elif len(on) == 0 and len(mid) == 0:
            ans.append("")
        else:
            ans.append("?")
    return ans
