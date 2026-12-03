"""Step 4 of the combined pipeline: read the answers and score them.

Usage:  python pipeline/run_reader_step.py [geometry ...]     (from the repository root)
        geometry = conventional / ai (default: every folder in pipeline/3_illum)

Reader: illumination/reader.py (same reader for every method).
  - bubble grid: reader.locate() registers the red printed form of the colour
    sheet from step 2 to a clean reference photo (layout_ref.npz); the grid is
    computed ONCE per photo, so all illumination methods are read at the same
    bubble positions and only the binarization differs.
  - a bubble is filled if >= 45 % of its box is ink in the step-3 binary image.
Ground truth: ANSWER_KEY in motion_blur/metrics.py (questions 1-60, 61-100 blank).

Writes pipeline/4_reader/
  results.csv   one row per photo x geometry x illumination method
  summary.csv   mean per geometry x illumination method, and per condition
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "illumination"), os.path.join(ROOT, "motion_blur")]
import illum  # noqa: E402
import reader  # noqa: E402
from metrics import TRUTH as TRUTH60  # noqa: E402

TRUTH = np.zeros((100, 5), bool)
TRUTH[:len(TRUTH60)] = TRUTH60
GEO_DIR = os.path.join(ROOT, "pipeline", "2_geometry")
ILL_DIR = os.path.join(ROOT, "pipeline", "3_illum")
OUT_DIR = os.path.join(ROOT, "pipeline", "4_reader")
METHODS = ["ours", "sauvola", "otsu"]


def read_log(path, key):
    if not os.path.exists(path):
        return {}
    return {tuple(r[k] for k in key): r for r in csv.DictReader(open(path))}


def condition(name):
    shape = name.split("_")[0]                       # tilt / bend / bendmild
    return shape, "shadow" in name, "blur" in name


geo_log = read_log(os.path.join(GEO_DIR, "geometry_log.csv"), ("photo", "method"))
deblur_log = read_log(os.path.join(ROOT, "pipeline", "1_deblur", "deblur_log.csv"), ("photo",))
geos = sys.argv[1:] or sorted(d for d in os.listdir(ILL_DIR) if os.path.isdir(os.path.join(ILL_DIR, d)))

os.makedirs(OUT_DIR, exist_ok=True)
res_path = os.path.join(OUT_DIR, "results.csv")
rows = [r for r in csv.DictReader(open(res_path))] if os.path.exists(res_path) else []
rows = [r for r in rows if r["geometry"] not in geos]          # re-running a branch replaces it

for geo in geos:
    for path in sorted(glob.glob(os.path.join(GEO_DIR, geo, "*.jpg")) + glob.glob(os.path.join(GEO_DIR, geo, "*.png"))):
        photo = os.path.basename(path)
        name = os.path.splitext(photo)[0]
        sheet = cv2.resize(cv2.imread(path), (illum.SHEET_W, illum.SHEET_H), interpolation=cv2.INTER_AREA)
        ref_bin = cv2.imread(os.path.join(ILL_DIR, geo, f"{name}__ours.png"), 0)
        grid = reader.locate(sheet, ref_bin)                    # same grid for all methods
        shape, shadow, blur = condition(name)
        g = geo_log.get((photo, geo), {})
        for m in METHODS:
            binary = cv2.imread(os.path.join(ILL_DIR, geo, f"{name}__{m}.png"), 0)
            pred = reader.fill_ratios(binary, grid) >= 0.45
            fp = int((pred & ~TRUTH).sum()); fn = int((~pred & TRUTH).sum())
            rows.append({"photo": photo, "geometry": geo, "illumination": m,
                         "shape": shape, "shadow": shadow, "blur": blur,
                         "deblurred": deblur_log.get((photo,), {}).get("deblurred", ""),
                         "geometry_check_ok": g.get("check_ok", ""),
                         "FP": fp, "FN": fn,
                         "bubble_acc": round(1 - (fp + fn) / TRUTH.size, 4),
                         "question_acc": round(float(np.mean(np.all(pred == TRUTH, axis=1))), 4)})
        print(geo, photo, " ".join(f"{r['illumination']}:{r['FP']}/{r['FN']}" for r in rows[-3:]), flush=True)

fields = list(rows[0])
with open(res_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def summarize(keys):
    acc = defaultdict(list)
    for r in rows:
        acc[tuple(str(r[k]) for k in keys)].append(r)
    out = []
    for k, rs in sorted(acc.items()):
        out.append(dict(zip(keys, k), n=len(rs),
                        bubble_acc=round(np.mean([float(r["bubble_acc"]) for r in rs]), 4),
                        question_acc=round(np.mean([float(r["question_acc"]) for r in rs]), 4),
                        FP=round(np.mean([int(r["FP"]) for r in rs]), 2),
                        FN=round(np.mean([int(r["FN"]) for r in rs]), 2)))
    return out


with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    for title, keys in [("by geometry x illumination", ["geometry", "illumination"]),
                        ("by condition (shape, shadow, blur) x geometry x illumination",
                         ["shape", "shadow", "blur", "geometry", "illumination"]),
                        ("by geometry self-check x geometry x illumination",
                         ["geometry_check_ok", "geometry", "illumination"])]:
        s = summarize(keys)
        w.writerow([title]); w.writerow(list(s[0])); w.writerows([list(r.values()) for r in s]); w.writerow([])
print("wrote", res_path, "and summary.csv")
