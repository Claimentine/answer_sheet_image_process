# Compare the deblurring methods on the blurred photos of the combined set, read by our reader
# (no team geometry / illumination step). Also checks one photo with a kernel measured by hand.
# Usage: python run_combo_methods.py <original folder> <Restormer folder>
import os
import sys
import glob
import numpy as np
import pandas as pd
import cv2

import omr
import metrics
from prepare_photos import upright, crop
from rectify import rectify
from deblur import deblur_photo
from blur import motion_psf

RAW_DIR = sys.argv[1] if len(sys.argv) > 1 else "../dataset/combo"
RESTORMER_DIR = sys.argv[2] if len(sys.argv) > 2 else "../pipeline/1_deblur"
HEIGHT = 2576
THRESHOLD = float(open("results/threshold.txt").read()) if os.path.exists("results/threshold.txt") else 0.32

# Kernel measured by hand from the streaks of the timing marks (length px, angle deg)
HAND_KERNELS = {"bendmild_shadow_blur_02": (10, 90)}


def load(path):
    img = upright(cv2.imread(path))
    img = cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)
    return crop(img)


def read(img):
    flat = rectify(img)
    try:
        grid = omr.build_grid(flat)
        return round(100 * metrics.accuracy(omr.read_answers(flat, grid, THRESHOLD)), 1)
    except Exception:
        return np.nan                       # bubble grid not found


rows = []
for path in sorted(glob.glob(os.path.join(RAW_DIR, "*blur*.jpg"))):
    name = os.path.basename(path)[:-4]
    raw = load(path)
    row = dict(photo=name,
               none=read(raw),
               wiener=read(deblur_photo(raw, "wiener")),     # kernel estimated from the photo
               rl=read(deblur_photo(raw, "rl")),
               restormer=read(cv2.imread(os.path.join(RESTORMER_DIR, name + ".jpg"))))
    if name in HAND_KERNELS:
        row["rl_hand_kernel"] = read(deblur_photo(raw, "rl", psf=motion_psf(*HAND_KERNELS[name])))
    rows.append(row)
    print(name, "done")

res = pd.DataFrame(rows).set_index("photo")
os.makedirs("results", exist_ok=True)
res.to_csv("results/combo_methods.csv")
print(res)
methods = ["none", "wiener", "rl", "restormer"]
print("\nFailed reads:\n", res[methods].isna().sum())
print("\nMean accuracy (%), failed = 0:\n", res[methods].fillna(0).mean().round(1))
