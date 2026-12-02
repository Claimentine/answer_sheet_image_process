"""Build the bubble template from the blank sheets and read every sheet.

Usage: python omr/run_omr.py [rectified_suffix]     (default suffix: full)
Reads geometry/results/rectified/<img>_<suffix>.png, writes omr/results/.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import omr

RECT = os.path.join(HERE, "..", "geometry", "results", "rectified")
OUT = os.path.join(HERE, "results")
os.makedirs(os.path.join(OUT, "overlay"), exist_ok=True)
suffix = sys.argv[1] if len(sys.argv) > 1 else "full"
BLANK = [9513, 9514, 9515, 9516, 9517]
FILLED = [9518, 9519, 9520, 9521, 9522, 9524, 9525, 9526, 9527, 9528]


def load(n):
    return cv2.imread(os.path.join(RECT, "IMG_%d_%s.png" % (n, suffix)))


def evaluate(reads):
    """Accuracy against a provisional ground truth: blanks are all-empty; the filled sheets are
    scored against their own consensus (per-bubble majority state, from the fully corrected input),
    pending manual verification by the team."""
    ref_reads = CONSENSUS
    gt_ans, gt_id = ref_reads
    rows = []
    for n in BLANK + FILLED:
        rd = reads[n]
        ga = np.zeros_like(rd.state) if n in BLANK else gt_ans
        gi = np.zeros_like(rd.id_state) if n in BLANK else gt_id
        acc3 = float((rd.state == ga).mean())
        sel_ok = float(((rd.state == omr.FILLED) == (ga == omr.FILLED)).mean())
        # question-level: the set of selected options is exactly right
        q_ok = float((((rd.state == omr.FILLED) == (ga == omr.FILLED)).all(1)).mean())
        id_ok = int((rd.id_string() == "619042100") if n in FILLED else 1)
        id_digits = float(np.mean([a == b for a, b in zip(rd.id_string(), "619042100")])) if n in FILLED else np.nan
        rows.append((n, acc3, sel_ok, q_ok, id_digits, int((rd.state == omr.FILLED).sum())))
    return rows


def main():
    global CONSENSUS
    # template is always learned from the fully corrected blanks
    tpl = omr.build_template([cv2.imread(os.path.join(RECT, "IMG_%d_full.png" % n)) for n in BLANK])
    cons_reads = [omr.read_sheet(cv2.imread(os.path.join(RECT, "IMG_%d_full.png" % n)), tpl) for n in FILLED]
    st = np.stack([r.state for r in cons_reads]); ids = np.stack([r.id_state for r in cons_reads])
    mode = lambda a: np.apply_along_axis(lambda v: np.bincount(v, minlength=3).argmax(), 0, a).astype(np.uint8)
    CONSENSUS = (mode(st), mode(ids))
    reads = {}
    for n in BLANK + FILLED:
        img = load(n)
        rd = omr.read_sheet(img, tpl)
        reads[n] = rd
        cv2.imwrite(os.path.join(OUT, "overlay", "IMG_%d_%s.jpg" % (n, suffix)), omr.draw(img, rd), [cv2.IMWRITE_JPEG_QUALITY, 90])
    rows = evaluate(reads)
    print("input: %s   (provisional GT: blanks all empty; filled = consensus of %d sheets)" % (suffix, len(FILLED)))
    print("image   3-class acc | selected-bubble acc | question acc | ID digits | #selected")
    for n, a3, sa, qa, idd, ns in rows:
        print("IMG_%d   %.4f   |   %.4f   |   %.3f   |   %s   |  %d" % (n, a3, sa, qa, "  -  " if np.isnan(idd) else "%d/9" % round(idd * 9), ns))
    f = [r for r in rows if r[0] in FILLED]
    print("filled sheets mean: 3-class %.4f | selected-bubble %.4f | question %.3f | ID digit %.3f" % (
        np.mean([r[1] for r in f]), np.mean([r[2] for r in f]), np.mean([r[3] for r in f]), np.mean([r[4] for r in f])))
    print("blank sheets: false-positive selected bubbles = %d" % sum(int((reads[n].state == omr.FILLED).sum() + (reads[n].id_state == omr.FILLED).sum()) for n in BLANK))
    import csv
    with open(os.path.join(OUT, "metrics_%s.csv" % suffix), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "acc_3class", "acc_selected", "acc_question", "id_digit_acc", "n_selected"]); w.writerows(rows)
    return reads


if __name__ == "__main__":
    main()
