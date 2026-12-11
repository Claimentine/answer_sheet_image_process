"""Synthetic motion-blur experiment.

Run:     python run_synthetic.py
Output:  results/  (tables and figure)  and  tuned_params.json
"""
import os
import json
import time
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

import omr
import metrics
from blur import motion_psf, add_blur
from deblur import wiener, rl
from kernel_estimation import estimate_psf

# ---------- Settings ----------

LENGTHS = [5, 15, 30, 45]
ANGLES = [0, 45, 90, 135]
TUNE_IDS = [0, 1, 2]
TEST_IDS = [3, 4, 5, 6, 7, 8, 9]
K_LIST = [0.001, 0.003, 0.01, 0.03, 0.1]
ITER_LIST = [5, 10, 20, 40, 80, 120]
OUT = "results"
os.makedirs(OUT, exist_ok=True)


# ---------- Photos, bubble grid and answer area ----------
# Synthetic blur does not move anything, so the grid found on the sharp photo is reused.
# Only the answer area (questions 1-60) is processed, to save time.

def answer_box(grid, margin=32):
    c, p = grid["centers"][:60], grid["pitch"]
    x0 = int(grid["timing_x"] - 0.5 * p) - margin
    y0 = int(c[..., 1].min() - p) - margin
    x1 = int(c[..., 0].max() + p) + margin
    y1 = int(c[..., 1].max() + p) + margin
    return x0, y0, x1, y1


def cut(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


photos, grids, boxes = [], [], []
for i in range(10):
    img = cv2.imread(f"data/sharp/sheet_{i}.jpg")
    grid = omr.build_grid(img)
    box = answer_box(grid)
    grid["centers"] = grid["centers"] - np.array(box[:2], np.float32)
    photos.append(img.astype(np.float32) / 255)
    grids.append(grid)
    boxes.append(box)


def read(img, i, threshold):
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return omr.read_answers(u8, grids[i], threshold)


def blurred_photo(i, L, a):
    return cut(add_blur(photos[i], motion_psf(L, a), seed=i * 1000 + L * 10 + a), boxes[i])


# ---------- Threshold (sharp tuning photos) ----------

candidates = np.round(np.arange(0.30, 0.42, 0.005), 3)
acc = [np.mean([metrics.accuracy(read(cut(photos[i], boxes[i]), i, t)) for i in TUNE_IDS]) for t in candidates]
THRESHOLD = float(np.median(candidates[np.array(acc) == max(acc)]))
print("Threshold:", THRESHOLD)
print("Sharp accuracy:", [f"{metrics.accuracy(read(cut(photos[i], boxes[i]), i, THRESHOLD)):.0%}" for i in range(10)])


# ---------- Tune K and iterations for each blur length (tuning photos) ----------

print("\nTuning...")
rows = []
for i in tqdm(TUNE_IDS):
    sharp = cut(photos[i], boxes[i])
    for L in LENGTHS:
        for a in ANGLES:
            psf = motion_psf(L, a)
            blurred = blurred_photo(i, L, a)
            for K in K_LIST:
                out = wiener(blurred, psf, K)
                rows.append(dict(length=L, method="wiener", value=K,
                                 acc=metrics.accuracy(read(out, i, THRESHOLD)), psnr=metrics.psnr(out, sharp)))
            for n, out in rl(blurred, psf, max(ITER_LIST), save_at=ITER_LIST).items():
                rows.append(dict(length=L, method="rl", value=n,
                                 acc=metrics.accuracy(read(out, i, THRESHOLD)), psnr=metrics.psnr(out, sharp)))

tune = pd.DataFrame(rows).groupby(["length", "method", "value"])[["acc", "psnr"]].mean().reset_index()
tune.to_csv(f"{OUT}/tuning.csv", index=False)


def best(L, method):
    t = tune[(tune.length == L) & (tune.method == method)]
    return t.sort_values(["acc", "psnr"], ascending=False).iloc[0]["value"]


PARAMS = {L: {"K": float(best(L, "wiener")), "iters": int(best(L, "rl"))} for L in LENGTHS}
print("\nAccuracy (%) of each candidate:")
print((100 * tune.pivot_table(index=["method", "value"], columns="length", values="acc")).round(1))
print("\nChosen parameters:")
print(pd.DataFrame(PARAMS).T)

with open("tuned_params.json", "w") as f:
    json.dump({str(L): v for L, v in PARAMS.items()}, f, indent=2)
with open(f"{OUT}/threshold.txt", "w") as f:
    f.write(str(THRESHOLD))


# ---------- Main experiment (test photos) ----------
# blurred | Wiener, R-L with the true kernel | Wiener, R-L with an estimated kernel

def closest_params(length):
    return PARAMS[min(LENGTHS, key=lambda x: abs(x - length))]


print("\nTesting...")
rows = []
for i in tqdm(TEST_IDS):
    sharp = cut(photos[i], boxes[i])
    rows.append(dict(image=i, length=0, angle=0, method="sharp",
                     acc=metrics.accuracy(read(sharp, i, THRESHOLD)), seconds=0))
    for L in LENGTHS:
        for a in ANGLES:
            psf = motion_psf(L, a)
            blurred = blurred_photo(i, L, a)

            t = time.time()
            L_est, a_est = estimate_psf((blurred * 255).astype(np.uint8))
            psf_est = motion_psf(L_est, a_est)
            t_est = time.time() - t

            p, p_est = PARAMS[L], closest_params(L_est)
            runs = {
                "blurred": lambda: blurred,
                "wiener": lambda: wiener(blurred, psf, p["K"]),
                "rl": lambda: rl(blurred, psf, p["iters"]),
                "wiener_est": lambda: wiener(blurred, psf_est, p_est["K"]),
                "rl_est": lambda: rl(blurred, psf_est, p_est["iters"]),
            }
            for name, run in runs.items():
                t = time.time()
                out = run()
                seconds = time.time() - t + (t_est if name.endswith("_est") else 0)
                filled = read(out, i, THRESHOLD)
                missed, extra = metrics.mark_errors(filled)
                rows.append(dict(image=i, length=L, angle=a, method=name, acc=metrics.accuracy(filled),
                                 missed=missed, extra=extra, psnr=metrics.psnr(out, sharp), seconds=seconds,
                                 est_length=L_est, est_angle=a_est))

res = pd.DataFrame(rows)

# Restormer: reuse the first run (same photos, same blur, same seeds; it has no parameters to tune)
old = pd.read_csv("previous_results.csv")
keep = (old.method == "restormer") & old.length.isin(LENGTHS) & old.angle.isin(ANGLES) & old.image.isin(TEST_IDS)
res = pd.concat([res, old[keep]], ignore_index=True)
res.to_csv(f"{OUT}/synthetic_results.csv", index=False)


# ---------- Results ----------

ORDER = ["blurred", "wiener", "rl", "wiener_est", "rl_est", "restormer"]
NAMES = {"blurred": "No deblurring", "wiener": "Wiener (true kernel)", "rl": "R-L (true kernel)",
         "wiener_est": "Wiener (estimated)", "rl_est": "R-L (estimated)", "restormer": "Restormer"}

d = res[res.method != "sharp"]
sharp_acc = 100 * res[res.method == "sharp"].acc.mean()
print(f"\nSharp baseline: {sharp_acc:.1f}%")

table = (100 * d.pivot_table(index="method", columns="length", values="acc")).reindex(ORDER).round(1)
table.index = [NAMES[m] for m in table.index]
print("\nQuestions read correctly (%), mean of 4 directions:")
print(table)
table.to_csv(f"{OUT}/accuracy_by_length.csv")

summary = d.groupby("method")[["psnr", "seconds", "missed", "extra"]].mean().reindex(ORDER).round(2)
summary.index = [NAMES[m] for m in summary.index]
print("\nPSNR, run time and mark errors (mean):")
print(summary)
summary.to_csv(f"{OUT}/summary.csv")

by_angle = (100 * d.pivot_table(index=["length", "angle"], columns="method", values="acc"))[ORDER].round(1)
by_angle.to_csv(f"{OUT}/accuracy_by_angle.csv")

colors = {"blurred": "#8A8F99", "wiener": "#2a78d6", "rl": "#eb6834",
          "wiener_est": "#2a78d6", "rl_est": "#eb6834", "restormer": "#1baf7a"}
plt.figure(figsize=(9, 5.5))
for m in ORDER:
    style = "--" if m.endswith("_est") else "-"
    plt.plot([0] + list(table.columns), [sharp_acc] + list(table.loc[NAMES[m]]), style,
             marker="o", lw=2.2, color=colors[m], label=NAMES[m])
plt.xlabel("Blur length (px)")
plt.ylabel("Questions read correctly (%)")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
plt.legend(frameon=False)
plt.savefig(f"{OUT}/accuracy_vs_length.png", dpi=150, bbox_inches="tight")


# ---------- Kernel estimation error ----------

e = d[d.method == "wiener_est"].copy()
e["length_error"] = (e.est_length - e.length).abs()
e["angle_error"] = ((e.est_angle - e.angle + 90) % 180 - 90).abs()
est = e.groupby("length")[["length_error", "angle_error"]].agg(["mean", "max"]).round(1)
print("\nKernel estimation error (px, degrees):")
print(est)
est.to_csv(f"{OUT}/kernel_estimation_error.csv")


# ---------- Wrong kernel (true blur: 30 px, 90 degrees) ----------

rows = []
for i in TEST_IDS:
    blurred = blurred_photo(i, 30, 90)
    for L, a in [(30, 90), (20, 90), (25, 90), (35, 90), (40, 90), (30, 85), (30, 80), (30, 75), (30, 60)]:
        psf = motion_psf(L, a)
        rows.append(dict(length=L, angle=a, method="wiener",
                         acc=metrics.accuracy(read(wiener(blurred, psf, PARAMS[30]["K"]), i, THRESHOLD))))
        rows.append(dict(length=L, angle=a, method="rl",
                         acc=metrics.accuracy(read(rl(blurred, psf, PARAMS[30]["iters"]), i, THRESHOLD))))
wrong = (100 * pd.DataFrame(rows).pivot_table(index=["length", "angle"], columns="method", values="acc")).round(1)
print("\nAccuracy (%) with a wrong kernel:")
print(wrong)
wrong.to_csv(f"{OUT}/wrong_kernel.csv")

print("\nDone. Results are in", OUT)
