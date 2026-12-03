"""Step 2 of the combined pipeline: geometric correction of the deblurred photos.

Usage:  python pipeline/run_geometry_step.py        (from the repository root)

Reads pipeline/1_deblur/*.jpg and writes, with the same file names,
  pipeline/2_geometry/conventional/   contour + self-check + SIFT fallback (geometry/robust.py)
  pipeline/2_geometry/ai/             SIFT pre-alignment + UVDoc (ai/uvdoc_correct.py)
Each output is a colour 1200 x 3106 upright sheet, ready for illum.illumination_correct().
pipeline/2_geometry/geometry_log.csv records the self-check of every output.
The AI branch needs `python setup_uvdoc.py` once.
"""
import csv
import glob
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "geometry"), os.path.join(ROOT, "ai")]
import robust  # noqa: E402
import uvdoc_correct  # noqa: E402

IN_DIR = os.path.join(ROOT, "pipeline", "1_deblur")
OUT_DIR = os.path.join(ROOT, "pipeline", "2_geometry")
METHODS = {
    "conventional": robust.correct_geometry_v2,
    "ai": lambda img: uvdoc_correct.correct_ai(img, variant="hybrid", register=False),
}

log = []
for method, correct in METHODS.items():
    os.makedirs(os.path.join(OUT_DIR, method), exist_ok=True)
    for path in sorted(glob.glob(os.path.join(IN_DIR, "*.jpg"))):
        name = os.path.basename(path)
        img = cv2.imread(path)
        t0 = time.perf_counter()
        r = correct(img)
        sec = time.perf_counter() - t0
        row = {"photo": name, "method": method, "output": r is not None, "check_ok": False,
               "timing_marks": "", "layout_ncc": "", "seconds": round(sec, 2)}
        if r is not None:
            cv2.imwrite(os.path.join(OUT_DIR, method, name), r.full, [cv2.IMWRITE_JPEG_QUALITY, 95])
            row.update(check_ok=r.check["ok"], timing_marks=r.check["marks"],
                       layout_ncc=round(float(r.check["ncc"]), 3))
        log.append(row)
        print("%-13s %-28s ok=%s marks=%s ncc=%s" % (method, name, row["check_ok"], row["timing_marks"], row["layout_ncc"]))

with open(os.path.join(OUT_DIR, "geometry_log.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(log[0]))
    w.writeheader()
    w.writerows(log)
