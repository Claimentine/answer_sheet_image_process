"""Step 3 of the combined pipeline: illumination correction + binarization.

Usage:  python pipeline/run_illum_step.py        (from the repository root)

Reads the colour sheets of step 2,  pipeline/2_geometry/<geometry>/*.jpg,
and writes, with the same base name, one binary PNG per illumination method:
  pipeline/3_illum/<geometry>/<name>__ours.png      red channel + background normalization + Sauvola
  pipeline/3_illum/<geometry>/<name>__sauvola.png   plain Sauvola (learning-free baseline)
  pipeline/3_illum/<geometry>/<name>__otsu.png      global Otsu (baseline)
<geometry> is "conventional" or "ai" (both geometry branches are kept).
Binary images: 1000 x 2590, ink = 0 (black), paper = 255.
pipeline/3_illum/illum_log.csv records the illumination non-uniformity index
of every input and the run time of each method.
"""
import csv
import glob
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "illumination"))
import illum  # noqa: E402

IN_DIR = os.path.join(ROOT, "pipeline", "2_geometry")
OUT_DIR = os.path.join(ROOT, "pipeline", "3_illum")
METHODS = ["ours", "sauvola", "otsu"]

log = []
for geo in sorted(d for d in os.listdir(IN_DIR) if os.path.isdir(os.path.join(IN_DIR, d))):
    os.makedirs(os.path.join(OUT_DIR, geo), exist_ok=True)
    for path in sorted(glob.glob(os.path.join(IN_DIR, geo, "*.jpg")) + glob.glob(os.path.join(IN_DIR, geo, "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        sheet = cv2.imread(path)
        sheet_std = cv2.resize(sheet, (illum.SHEET_W, illum.SHEET_H), interpolation=cv2.INTER_AREA)
        row = {"photo": os.path.basename(path), "geometry": geo,
               "nonuniformity_index": round(illum.nonuniformity_index(sheet_std), 3)}
        for m in METHODS:
            t0 = time.perf_counter()
            binary = illum.illumination_correct(sheet, m)
            row[f"seconds_{m}"] = round(time.perf_counter() - t0, 3)
            cv2.imwrite(os.path.join(OUT_DIR, geo, f"{name}__{m}.png"), binary)
        log.append(row)
        print(geo, row["photo"], "index", row["nonuniformity_index"], flush=True)

with open(os.path.join(OUT_DIR, "illum_log.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(log[0]))
    w.writeheader()
    w.writerows(log)
print("wrote", len(log) * len(METHODS), "binary images to", OUT_DIR)
