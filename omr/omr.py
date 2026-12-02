"""Bubble reading on geometrically rectified ParScore sheets (1200 x 3106 px frame).

Pipeline
  build_template(blank rectified sheets)   -> Template  (bubble grid learned from blank cards)
  read_sheet(rectified image, template)    -> Reading   (selected options per question + ID digits)

Grid localisation
  * rows of the 100-question block: y from the left-edge timing marks (one mark per row)
  * columns / ID grid: x,y from the blank-sheet template, then each block is snapped to the sheet
    by normalised cross-correlation of the *printed* (red) layer, so local bends are absorbed
Bubble decision
  * the red channel hides the red print (outlines, letters) and keeps pencil, so the darkness
    map d = 1 - R / paper_level contains only the user's marks
  * a bubble is SELECTED only if the mark covers most of the box; unfilled bubbles are EMPTY;
    anything in between (light, partial, erased, scribble) is IMPROPER and not counted
"""
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geometry"))
import metrics  # noqa: E402

EMPTY, IMPROPER, FILLED = 0, 1, 2
OPTIONS = "ABCDE"
ROI_W, ROI_H = 28, 14  # core region inside a bubble box (box is ~38 x 22 px)
DARK_D = 0.45  # darkness above which a pixel counts as pencil
# thresholds sit in the empty gaps of the coverage histogram over all 15 sheets (8.5k bubbles):
# empty <= 0.08 | improper 0.2-0.5 | filled >= 0.6
FILLED_COV = 0.55  # coverage of the ROI needed to be a proper fill
EMPTY_COV = 0.12  # coverage below which the bubble counts as untouched

# coarse layout of the form in the 1200-px-wide rectified frame (one-off description; the exact
# grid is measured from the blank sheets)
ANS_BLOCK_X = [(110, 420), (430, 740)]
ID_BBOX = (765, 1060, 1195, 1545)  # x0, y0, x1, y1 : bubble grid only (used to measure the grid)
ID_SNAP_BBOX = (745, 890, 1200, 1560)  # whole ID block incl. title bar + handwriting row: non-periodic anchors
N_ROWS, N_ID_COLS, N_ID_ROWS = 50, 9, 10
SNAP = {"ans0": 16, "ans1": 16, "id": 50}  # search radius (px) for block snapping


def redness(img_bgr):
    """Printed-ink layer: high where the (red) print is, ~0 on paper and on pencil."""
    return np.clip(img_bgr[:, :, 2].astype(np.int16) - img_bgr[:, :, 1].astype(np.int16), 0, 255).astype(np.uint8)


def darkness(img_bgr):
    """Pencil-darkness map in [0, 1] from the red channel, normalised by the local paper level."""
    r = img_bgr[:, :, 2]
    bg = cv2.morphologyEx(r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    bg = cv2.GaussianBlur(bg, (0, 0), 8)
    return np.clip(1.0 - r.astype(np.float32) / np.maximum(bg, 1).astype(np.float32), 0, 1)


def _segments(v, thr):
    on = v > thr
    out, s = [], None
    for i, x in enumerate(on):
        if x and s is None:
            s = i
        if (not x) and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(v) - 1))
    return out


def _fit_period(profile, x0, pmin=44.0, pmax=50.0):
    """Fundamental period and phase of a roughly periodic 1-D ink profile."""
    xs = np.arange(len(profile)) + x0
    p = profile - profile.mean()
    best = None
    for P in np.arange(pmin, pmax, 0.05):
        w = 2 * np.pi / P
        c, s = (p * np.cos(w * xs)).sum(), (p * np.sin(w * xs)).sum()
        amp = np.hypot(c, s)
        if best is None or amp > best[0]:
            best = (amp, P, np.arctan2(s, c) / w)
    return best[1], best[2]


def _centers(P, ph, lo, hi):
    k0 = int(np.ceil((lo - ph) / P))
    out = []
    k = k0
    while ph + k * P <= hi:
        out.append(ph + k * P); k += 1
    return np.array(out)


@dataclass
class Template:
    marks_ref: np.ndarray            # (61, 2) timing-mark centres
    row_dy: float                    # bubble-row centre minus its timing mark's y
    ans_x: np.ndarray                # (2 blocks, 5 options) x centres
    id_x: np.ndarray                 # (9,)
    id_y: np.ndarray                 # (10,)
    patches: dict = field(default_factory=dict)  # block -> (x0, y0, redness patch)
    n_blank: int = 0


def build_template(blanks):
    """Learn the bubble grid from blank rectified sheets (median image, no manual measurement)."""
    med = np.median(np.stack(blanks), axis=0).astype(np.uint8)
    marks, mode, ngood = metrics.build_reference([metrics.timing_marks(b) for b in blanks])
    ink = (med[:, :, 1] < 145).astype(np.float64)
    ya, yb = int(marks[11, 1] - 25), int(marks[-1, 1] + 25)

    # option columns: the last five ink segments of each block are the letters A..E
    ans_x = []
    for (xa, xb) in ANS_BLOCK_X:
        prof = np.convolve(ink[ya:yb, xa:xb].sum(0), np.ones(5) / 5, "same")
        segs = _segments(prof, 0.12 * prof.max())[-5:]
        ans_x.append([xa + (a + b) / 2.0 for a, b in segs])
    ans_x = np.array(ans_x)

    # vertical phase of the bubble rows relative to the timing marks
    prof = ink[ya:yb, int(ans_x[0, 0]) - 15:int(ans_x[0, 4]) + 15].sum(1)
    P, ph = _fit_period(prof, ya)
    cy = _centers(P, ph, ya, yb)
    row_y_marks = marks[11:61, 1]
    row_dy = float(np.median([cy[np.argmin(np.abs(cy - m))] - m for m in row_y_marks]))

    # ID grid
    x0, y0, x1, y1 = ID_BBOX
    reg = ink[y0:y1, x0:x1]
    Px, phx = _fit_period(reg.sum(0), x0)
    Py, phy = _fit_period(reg.sum(1), y0)
    id_x = _centers(Px, phx, x0, x1)[:N_ID_COLS]
    id_y = _centers(Py, phy, y0, y1)[:N_ID_ROWS]

    red = redness(med)
    patches = {
        "ans0": (ANS_BLOCK_X[0][0], ya, red[ya:yb, ANS_BLOCK_X[0][0]:ANS_BLOCK_X[0][1]]),
        "ans1": (ANS_BLOCK_X[1][0], ya, red[ya:yb, ANS_BLOCK_X[1][0]:ANS_BLOCK_X[1][1]]),
        "id": (ID_SNAP_BBOX[0], ID_SNAP_BBOX[1], red[ID_SNAP_BBOX[1]:ID_SNAP_BBOX[3], ID_SNAP_BBOX[0]:ID_SNAP_BBOX[2]]),
    }
    return Template(marks, row_dy, ans_x, id_x, id_y, patches, len(blanks))


def _snap(red, patch, x0, y0, radius):
    """Translation (dx, dy) that best aligns the template patch to this sheet (NCC)."""
    h, w = patch.shape
    xa, ya = max(x0 - radius, 0), max(y0 - radius, 0)
    xb, yb = min(x0 + w + radius, red.shape[1]), min(y0 + h + radius, red.shape[0])
    win = red[ya:yb, xa:xb]
    if win.shape[0] < h or win.shape[1] < w:  # predicted position falls outside the image
        return 0, 0, 0.0
    res = cv2.matchTemplate(win, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return loc[0] + xa - x0, loc[1] + ya - y0, float(score)


def snap_profile(red, patch, x0, y0, radius, n_chunks, local_radius=10, min_score=0.4):
    """Piecewise alignment of a block: a global NCC shift, then one refinement per horizontal chunk
    (searched within +/- local_radius of the global shift). Returns the global score and a function
    y -> (dx, dy) that interpolates the chunk shifts, absorbing slow scale/shear inside the block."""
    gx, gy, gs = _snap(red, patch, x0, y0, radius)
    h = patch.shape[0]
    edges = np.linspace(0, h, n_chunks + 1).astype(int)
    ys, dxs, dys = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sx, sy, sc = _snap(red, patch[a:b], x0 + gx, y0 + a + gy, local_radius)
        if sc < min_score:
            sx, sy = 0, 0
        ys.append(y0 + (a + b) / 2.0 + gy + sy); dxs.append(gx + sx); dys.append(gy + sy)
    ys, dxs, dys = np.array(ys), np.array(dxs, float), np.array(dys, float)
    order = np.argsort(ys)
    return gs, (lambda y: (float(np.interp(y, ys[order], dxs[order])), float(np.interp(y, ys[order], dys[order]))))


def refine_block(red, patch, x0, y0, gx, row_y, base_y, n_chunks=5, radius=12, min_score=0.4):
    """Per-chunk (dx, dy) refinement of an answer block *around the timing-mark prediction*.

    The marks sit at the far left; if the corrected image still has some skew or warp, a block
    further right can sit a few px higher or lower than its marks say. Each chunk of rows is
    matched to the printed layer within +/- radius of the predicted position (well under the
    47-px row pitch, so it cannot jump a row). Returns per-row (dx, extra_dy)."""
    h = patch.shape[0]
    edges = np.linspace(0, h, n_chunks + 1).astype(int)
    off = row_y - base_y  # what the marks already explain
    ys, dxs, dys = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        inside = (base_y >= y0 + a) & (base_y < y0 + b)
        dy0 = int(round(float(np.median(off[inside])))) if inside.any() else 0
        sx, sy, sc = _snap(red, patch[a:b], x0 + gx, y0 + a + dy0, radius)
        if sc < min_score:
            sx, sy = 0, 0
        ys.append(y0 + (a + b) / 2.0 + dy0); dxs.append(gx + sx); dys.append(sy)
    order = np.argsort(ys)
    ys, dxs, dys = np.array(ys)[order], np.array(dxs, float)[order], np.array(dys, float)[order]
    return np.interp(row_y, ys, dxs), np.interp(row_y, ys, dys)


def assign_mark_indices(marks, n_ref):
    """Index of every detected timing mark (0 = top header mark ... n_ref-1 = row 50).

    Marks are numbered *sequentially* from the bottom one (anchor), stepping by the number of
    pitches between neighbours, so a gap is a missed mark rather than a mismatch. Nearest-neighbour
    matching to a reference would mis-number a whole row once the sheet bows by > half a pitch
    (9526 bows by 46 px at mid-sheet)."""
    y = marks[:, 1]
    pitch = float(np.median(np.diff(y)))
    steps = np.r_[0, np.maximum(1, np.round(np.diff(y) / pitch))].astype(int)
    idx = np.cumsum(steps)
    idx = idx - idx[-1] + (n_ref - 1)
    return idx


def row_positions(marks, tpl):
    """y of the 50 bubble rows, taken from each row's own timing mark. A bowed sheet moves
    marks and rows together, so this absorbs the non-rigid y-deformation a homography cannot."""
    ref = tpl.marks_ref
    n = len(ref)
    y = np.full(n, np.nan)
    dxs = []
    if len(marks) >= 20:
        idx = assign_mark_indices(marks, n)
        for k, (mx, my) in zip(idx, marks):
            if 0 <= k < n:
                y[k] = my; dxs.append(mx - ref[k, 0])
    ok = ~np.isnan(y)
    if ok.sum() < 20:  # fall back to the template rows
        y = ref[:, 1].copy()
    else:  # interpolate missed marks (and extrapolate flat offset at the ends)
        off = np.interp(np.arange(n), np.where(ok)[0], (y - ref[:, 1])[ok])
        y = ref[:, 1] + off
    return y[11:] + tpl.row_dy, (float(np.median(dxs)) if dxs else 0.0), int((~ok).sum())


@dataclass
class Reading:
    state: np.ndarray       # (100, 5) EMPTY / IMPROPER / FILLED
    coverage: np.ndarray    # (100, 5)
    id_state: np.ndarray    # (10, 9)
    id_cov: np.ndarray      # (10, 9)
    centers: dict           # for visualisation
    info: dict

    def selected(self):
        """{question number (1-100): 'ACE'} for questions with at least one proper fill."""
        out = {}
        for q in range(100):
            s = "".join(OPTIONS[o] for o in range(5) if self.state[q, o] == FILLED)
            if s:
                out[q + 1] = s
        return out

    def improper(self):
        return {q + 1: "".join(OPTIONS[o] for o in range(5) if self.state[q, o] == IMPROPER)
                for q in range(100) if (self.state[q] == IMPROPER).any()}

    def id_string(self):
        s = ""
        for c in range(N_ID_COLS):
            f = np.where(self.id_state[:, c] == FILLED)[0]
            s += str(f[0]) if len(f) == 1 else "?"  # none, several, or only improper fills
        return s


def classify(cov, mean_d):
    if cov >= FILLED_COV:
        return FILLED
    if cov < EMPTY_COV and mean_d < 0.25:
        return EMPTY
    return IMPROPER


def _roi_stats(d, cx, cy, w=ROI_W, h=ROI_H):
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    roi = d[max(y0, 0):y0 + h, max(x0, 0):x0 + w]
    if roi.size == 0:
        return 0.0, 0.0
    return float((roi > DARK_D).mean()), float(roi.mean())


def read_sheet(img, tpl, refine_rows=False):
    marks = metrics.timing_marks(img)
    row_y, mark_dx, missed = row_positions(marks, tpl)
    red = redness(img)
    d = darkness(img)
    info = dict(marks_missed=missed, mark_dx=mark_dx)

    # ---- 100-question block
    state = np.zeros((100, 5), np.uint8)
    cov = np.zeros((100, 5))
    centers = {"ans": np.zeros((100, 5, 2)), "id": np.zeros((N_ID_ROWS, N_ID_COLS, 2))}
    for b in range(2):
        x0, y0, patch = tpl.patches["ans%d" % b]
        sc, shift = snap_profile(red, patch, x0, y0, SNAP["ans%d" % b], n_chunks=5, local_radius=8)
        info["snap_ans%d" % b] = (round(shift(row_y[0])[0], 1), round(shift(row_y[-1])[0], 1), round(sc, 2))
        if refine_rows:
            gx = _snap(red, patch, x0, y0, SNAP["ans%d" % b])[0]
            row_dx, row_ddy = refine_block(red, patch, x0, y0, gx, row_y, tpl.marks_ref[11:, 1] + tpl.row_dy)
        else:
            row_dx = np.array([shift(y)[0] for y in row_y])
            row_ddy = np.zeros(N_ROWS)
        for i in range(N_ROWS):
            q = i + 50 * b
            for o in range(5):
                cx, cy = tpl.ans_x[b, o] + row_dx[i], row_y[i] + row_ddy[i]
                c, m = _roi_stats(d, cx, cy)
                cov[q, o] = c
                state[q, o] = classify(c, m)
                centers["ans"][q, o] = (cx, cy)

    # ---- ID block
    x0, y0, patch = tpl.patches["id"]
    sc, shift = snap_profile(red, patch, x0, y0, SNAP["id"], n_chunks=2, local_radius=12)
    info["snap_id"] = (shift(tpl.id_y[0]), shift(tpl.id_y[-1]), round(sc, 2))
    id_state = np.zeros((N_ID_ROWS, N_ID_COLS), np.uint8)
    id_cov = np.zeros((N_ID_ROWS, N_ID_COLS))
    for r in range(N_ID_ROWS):
        for c in range(N_ID_COLS):
            sx, sy = shift(tpl.id_y[r])
            cx, cy = tpl.id_x[c] + sx, tpl.id_y[r] + sy
            cv_, m = _roi_stats(d, cx, cy)
            id_cov[r, c] = cv_
            id_state[r, c] = classify(cv_, m)
            centers["id"][r, c] = (cx, cy)
    return Reading(state, cov, id_state, id_cov, centers, info)


COLORS = {EMPTY: None, IMPROPER: (0, 165, 255), FILLED: (0, 200, 0)}  # BGR: orange / green


def draw(img, rd):
    """Overlay: green = selected, orange = improper fill, thin grey = empty bubble."""
    vis = img.copy()
    for state, cen in ((rd.state, rd.centers["ans"].reshape(-1, 2)), (rd.id_state, rd.centers["id"].reshape(-1, 2))):
        for s, (cx, cy) in zip(state.reshape(-1), cen):
            x0, y0 = int(round(cx - ROI_W / 2)), int(round(cy - ROI_H / 2))
            col = COLORS[int(s)] or (170, 170, 170)
            cv2.rectangle(vis, (x0, y0), (x0 + ROI_W, y0 + ROI_H), col, 3 if s else 1)
    return vis
