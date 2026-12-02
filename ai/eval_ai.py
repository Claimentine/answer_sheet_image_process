"""Compare conventional and learning-based geometry on one split, scored by the same reader.

Usage:  python ai/eval_ai.py dev
        python ai/eval_ai.py test     (run once, after all choices are fixed on dev)

Metrics per photo
  read_exact     every bubble's selected / not-selected state is right and the ID matches
  mark_recall    fraction of the truly selected answer bubbles that were found
  false_marks    answer bubbles reported selected that are not
  id_digit_acc   correct ID digits / 9
  disp_med/p90   displacement (px, 1200-px frame) of printed features vs. the blank template
Note: question accuracy is not used as a headline number - 74 of 100 questions are blank,
so reading nothing at all already scores about 0.74.
Writes ai/results/ai_<split>.csv and the rectified images to ai/results/rectified/<method>/.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uvdoc_correct as U  # noqa: E402  (also puts geometry/ on the path)
sys.path.insert(0, os.path.join(U.ROOT, "omr"))
import geom  # noqa: E402
import metrics  # noqa: E402
import omr  # noqa: E402
import robust  # noqa: E402

DATA = os.path.join(U.ROOT, "dataset")
RECT = os.path.join(U.ROOT, "geometry", "results", "rectified", "IMG_%d_full.png")
OUT = os.path.join(HERE, "results")
ID_TRUE = "619042100"

METHODS = {
    "conv-contour": robust.correct_by_contour,
    "conv-features": robust.correct_by_features,
    "ai-raw-noreg": lambda im: U.correct_ai(im, "raw", register=False),
    "ai-raw": lambda im: U.correct_ai(im, "raw"),
    "ai-crop": lambda im: U.correct_ai(im, "crop"),
    "ai-hybrid-noreg": lambda im: U.correct_ai(im, "hybrid", register=False),
    "ai-hybrid": lambda im: U.correct_ai(im, "hybrid"),
}


def main(split):
    tpl = omr.build_template([cv2.imread(RECT % n) for n in (9513, 9514, 9515, 9516, 9517)])
    gt = omr.read_sheet(cv2.imread(RECT % 9522), tpl).state == omr.FILLED  # team-verified reading
    tfeat = metrics.sift_features(cv2.imread(robust.ASSET))
    U.load_model()
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"), encoding="utf-8")) if r["split"] == split]
    out = []
    for r in rows:
        bgr, _ = geom.load_image(os.path.join(DATA, r["file"]))
        blank = r["sheet"] == "blank"
        truth = np.zeros_like(gt) if blank else gt
        line = []
        for name, fn in METHODS.items():
            t0 = time.perf_counter()
            res = fn(bgr)
            dt = time.perf_counter() - t0
            rec = dict(image=r["image"], background=r["background"], sheet=r["sheet"], method=name, runtime_s=round(dt, 2),
                       check_ok=0, read_exact_oldreader=0, read_exact=0, mark_recall="" if blank else 0.0, false_marks=0,
                       id_digit_acc="" if blank else 0.0, disp_med_px="", disp_p90_px="")
            if res is not None:
                d = os.path.join(OUT, "rectified", name)
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, r["image"] + ".jpg"), res.full, [cv2.IMWRITE_JPEG_QUALITY, 92])
                def is_exact(x):
                    ok = bool(((x.state == omr.FILLED) == truth).all())
                    return ok and (not (x.id_state == omr.FILLED).any() if blank else x.id_string() == ID_TRUE)

                # old reader = the one behind the conventional-only results (rows from left marks only)
                rec["read_exact_oldreader"] = int(is_exact(omr.read_sheet(res.full, tpl)))
                rd = omr.read_sheet(res.full, tpl, refine_rows=True)
                sel = rd.state == omr.FILLED
                exact = is_exact(rd)
                if not blank:
                    ids = rd.id_string()
                    rec["mark_recall"] = round(float((sel & truth).sum() / truth.sum()), 3)
                    rec["id_digit_acc"] = round(float(np.mean([a == b for a, b in zip(ids, ID_TRUE)])), 3)
                rec.update(check_ok=int(res.ok), read_exact=int(exact), false_marks=int((sel & ~truth).sum()))
                disp = metrics.pair_displacement(metrics.sift_features(res.full), tfeat, ransac_px=60.0)
                if disp is not None:
                    rec.update(disp_med_px=round(float(np.median(disp)), 2), disp_p90_px=round(float(np.percentile(disp, 90)), 2))
            out.append(rec)
            line.append("%s=%d" % (name, rec["read_exact"]))
        print(r["image"], r["background"], " ".join(line), flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ai_%s.csv" % split)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    summarize(out, split)


def summarize(out, split):
    bgs = sorted({o["background"] for o in out})
    print("\n=== %s: photos read exactly, OLD reader ===" % split)
    for m in METHODS:
        s = [o for o in out if o["method"] == m]
        print("%-16s %d/%d" % (m, sum(int(o["read_exact_oldreader"]) for o in s), len(s)))
    print("\n=== %s: photos read exactly, reader with per-block vertical refinement ===" % split)
    print("%-16s " % "method" + " ".join("%-13s" % b for b in bgs) + " ALL")
    for m in METHODS:
        cells = []
        for b in bgs + [None]:
            s = [o for o in out if o["method"] == m and (b is None or o["background"] == b)]
            cells.append("%d/%d" % (sum(int(o["read_exact"]) for o in s), len(s)))
        print("%-16s " % m + " ".join("%-13s" % c for c in cells[:-1]) + " " + cells[-1])
    print("\n%-16s %-11s %-11s %-9s %-14s %-14s %-9s" % ("method", "mark recall", "false marks", "ID digit", "disp median px", "disp p90 px", "runtime s"))
    for m in METHODS:
        s = [o for o in out if o["method"] == m]
        num = lambda k: [float(o[k]) for o in s if o[k] != ""]
        dm, dp = num("disp_med_px"), num("disp_p90_px")
        print("%-16s %-11.3f %-11d %-9.3f %-14s %-14s %-9.2f" % (
            m, np.mean(num("mark_recall")), sum(int(o["false_marks"]) for o in s), np.mean(num("id_digit_acc")),
            "%.1f (n=%d)" % (np.median(dm), len(dm)) if dm else "-", "%.1f" % np.median(dp) if dp else "-",
            np.median(num("runtime_s"))))


if __name__ == "__main__":
    main(sys.argv[1])
