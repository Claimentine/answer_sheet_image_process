import numpy as np
import cv2

OPTIONS = "ABCDE"


def find_timing_marks(gray):
    """Black marks on the left edge of the sheet: one per row."""
    bw = (gray < 90).astype(np.uint8)
    n, _, stats, cent = cv2.connectedComponentsWithStats(bw)
    marks = [(cent[i][0], cent[i][1]) for i in range(1, n)
             if 150 < stats[i, 4] < 3000 and stats[i, 2] > 1.8 * stats[i, 3]]
    xs = np.array([m[0] for m in marks])
    x0 = xs[np.argmax([np.sum(np.abs(xs - x) < 15) for x in xs])]   # the most crowded column
    column = sorted([m for m in marks if abs(m[0] - x0) < 15], key=lambda m: m[1])
    return float(np.median([m[0] for m in column])), np.array([m[1] for m in column])


def build_grid(img):
    """Centres of all bubbles: array (100 questions, 5 options, xy)."""
    xm, ys = find_timing_marks(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    rows = ys[-50:]                                  # last 50 marks = rows 1-50
    pitch = float(np.median(np.diff(rows)))

    # Column positions from the form layout, snapped to the printed letters
    dark = (img[..., 2] < 130).astype(np.uint8)
    dark[: int(rows[0] - pitch / 2)] = 0
    dark[int(rows[-1] + pitch / 2):] = 0
    n, _, stats, cent = cv2.connectedComponentsWithStats(dark)
    blobs = np.array([cent[i][0] for i in range(1, n) if 40 < stats[i, 4] < 1500 and stats[i, 3] < pitch])
    cols = []
    for start in (2.11, 9.11):                       # option A of the left / right column, in pitches
        for k in range(5):
            x = xm + (start + k) * pitch
            near = blobs[np.abs(blobs - x) < 0.3 * pitch]
            cols.append(np.median(near) if len(near) > 5 else x)
    cols = np.array(cols).reshape(2, 5)

    centers = np.array([[(cols[q // 50, k], rows[q % 50]) for k in range(5)] for q in range(100)], np.float32)
    return {"centers": centers, "pitch": pitch, "timing_x": xm}


def bubble_scores(img, grid, n_questions=100):
    """Darkness of each bubble, 0 = blank paper, 1 = black."""
    red = img[..., 2].astype(np.float32)             # red print almost vanishes, pencil stays dark
    k = int(3 * grid["pitch"]) | 1
    paper = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), grid["pitch"])
    norm = red / np.maximum(paper, 1)

    hw, hh = 0.30 * grid["pitch"], 0.26 * grid["pitch"]
    scores = np.zeros((n_questions, 5), np.float32)
    for q in range(n_questions):
        for k in range(5):
            x, y = grid["centers"][q, k]
            box = norm[int(y - hh): int(y + hh) + 1, int(x - hw): int(x + hw) + 1]
            scores[q, k] = 1 - box.mean()
    return scores


def read_answers(img, grid, threshold, n_questions=60):
    """Filled (True) / blank (False) for every bubble."""
    return bubble_scores(img, grid, n_questions) > threshold


def to_letters(filled):
    return ["".join(OPTIONS[k] for k in range(5) if row[k]) for row in filled]


def draw(img, grid, filled, truth):
    """Green = read correctly as filled, purple = missed, red = false mark."""
    out = img.copy()
    hw, hh = int(0.30 * grid["pitch"]), int(0.26 * grid["pitch"])
    for q in range(len(truth)):
        for k in range(5):
            x, y = map(int, grid["centers"][q, k])
            if filled[q, k] and truth[q, k]:
                color = (0, 170, 0)
            elif truth[q, k]:
                color = (255, 0, 255)
            elif filled[q, k]:
                color = (0, 0, 255)
            else:
                continue
            cv2.rectangle(out, (x - hw, y - hh), (x + hw, y + hh), color, 3)
    return out
