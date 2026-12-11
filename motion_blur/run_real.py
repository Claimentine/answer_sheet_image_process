"""Real blurred photos.

Pipeline for each photo:  turn upright -> crop to the sheet -> deblur -> straighten -> read answers
(deblurring goes before straightening, because straightening would bend the blur kernel)

Put the photos in data/real/, run run_synthetic.py first (for tuned_params.json), then:
         python run_real.py
Output:  results/real/  and  results/real_*.csv
"""
import os
import glob
import time
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import omr
import metrics
from deblur import deblur_photo
from kernel_estimation import estimate_psf
from prepare_photos import upright, crop
from rectify import rectify

# ---------- Settings ----------

METHODS = ["none", "wiener", "rl", "restormer"]   # remove "restormer" if there is no GPU
OUT = "results/real"
HEIGHT = 2576                      # height of our sharp photos; real photos are resized to match
os.makedirs(OUT, exist_ok=True)

THRESHOLD = 0.32
if os.path.exists("results/threshold.txt"):
    THRESHOLD = float(open("results/threshold.txt").read())

paths = sorted(glob.glob("data/real/*.jpg") + glob.glob("data/real/*.jpeg") + glob.glob("data/real/*.png"))
print(len(paths), "photos | threshold =", THRESHOLD)


def load(path):
    img = upright(cv2.imread(path))
    scale = HEIGHT / img.shape[0]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return crop(img)


def try_read(img):
    """Answers and grid, or (None, None) if the grid cannot be found."""
    try:
        grid = omr.build_grid(img)
        return omr.read_answers(img, grid, THRESHOLD), grid
    except Exception:
        return None, None


# ---------- Estimated blur of each photo ----------

rows = []
for p in paths:
    photo = load(p)
    L, a = estimate_psf(photo)
    sharpness = cv2.Laplacian(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    rows.append(dict(photo=os.path.basename(p), est_length=round(L, 1), est_angle=round(a, 1),
                     sharpness=round(sharpness, 1)))
blur_info = pd.DataFrame(rows)
print("\nEstimated blur:")
print(blur_info.to_string(index=False))
blur_info.to_csv("results/real_blur_estimates.csv", index=False)


# ---------- Deblur, straighten and read ----------

rows = []
for p in tqdm(paths):
    photo = load(p)
    name = os.path.splitext(os.path.basename(p))[0]
    for m in METHODS:
        t = time.time()
        out = photo if m == "none" else deblur_photo(photo, m)
        seconds = time.time() - t
        flat = rectify(out)
        cv2.imwrite(f"{OUT}/{name}_{m}.jpg", flat)

        filled, grid = try_read(flat)
        if filled is None:
            rows.append(dict(photo=name, method=m, acc=np.nan, missed=np.nan, extra=np.nan,
                             seconds=seconds, failed=True))
            continue
        missed, extra = metrics.mark_errors(filled)
        rows.append(dict(photo=name, method=m, acc=metrics.accuracy(filled), missed=missed, extra=extra,
                         seconds=seconds, failed=False))
        cv2.imwrite(f"{OUT}/{name}_{m}_marked.jpg", omr.draw(flat, grid, filled, metrics.TRUTH))

real = pd.DataFrame(rows)
real.to_csv("results/real_results.csv", index=False)


# ---------- Results ----------
# accuracy: mean over photos where the grid was found;  failed: photos where it was not

summary = real.groupby("method").agg(accuracy=("acc", "mean"), failed=("failed", "sum"),
                                     missed=("missed", "mean"), extra=("extra", "mean"),
                                     seconds=("seconds", "mean")).reindex(METHODS)
summary["accuracy"] = 100 * summary["accuracy"]
print("\nSummary (accuracy in %, failed = grid not found):")
print(summary.round(2))
summary.round(2).to_csv("results/real_summary.csv")

per_photo = (100 * real.pivot_table(index="photo", columns="method", values="acc"))
per_photo = per_photo[[m for m in METHODS if m in per_photo.columns]].round(1)
print("\nAccuracy (%) of every photo:")
print(per_photo)
per_photo.to_csv("results/real_per_photo.csv")

print("\nDone. Straightened images with marked bubbles are in", OUT)
