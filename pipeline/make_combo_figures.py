"""Figures for the combined-artifact experiment (run after run_reader_step.py).
Usage: python pipeline/make_combo_figures.py      (from the repository root)
Writes pipeline/4_reader/figures/
  fig_combo_accuracy.png    bubble accuracy per illumination method, by geometry branch and sheet shape
  fig_combo_example.png     one photo through the pipeline, with the reading overlaid
  fig_combo_failure.png     a bent sheet: errors come from the bubble grid, not the binarization
Overlay: green = filled and read as filled, red = filled but missed, orange = blank read as filled."""
import csv, os, sys
from collections import defaultdict
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "illumination"), os.path.join(ROOT, "motion_blur")]
import illum, reader
from metrics import TRUTH as TRUTH60
TRUTH = np.zeros((100, 5), bool); TRUTH[:len(TRUTH60)] = TRUTH60
P = os.path.join(ROOT, "pipeline"); OUT = os.path.join(P, "4_reader", "figures")
os.makedirs(OUT, exist_ok=True)
METHODS = [("otsu", "Otsu (baseline)", "#1f77b4"), ("sauvola", "Sauvola", "#ff7f0e"), ("ours", "Ours (red + bg norm)", "#d62728")]

# ---- 1. accuracy bars
rows = list(csv.DictReader(open(os.path.join(P, "4_reader", "results.csv"))))
acc = defaultdict(list)
for r in rows:
    shape = "tilted" if r["shape"] == "tilt" else "bent"
    acc[(r["geometry"], shape, r["illumination"])].append(float(r["bubble_acc"]) * 100)
groups = [(g, s) for g in ["conventional", "ai"] for s in ["tilted", "bent"]]
fig, ax = plt.subplots(figsize=(9, 4.3)); x = np.arange(len(groups)); w = 0.26
for i, (m, lab, col) in enumerate(METHODS):
    v = [np.mean(acc[(g, s, m)]) for g, s in groups]
    b = ax.bar(x + (i - 1) * w, v, w, label=lab, color=col)
    ax.bar_label(b, fmt="%.1f", fontsize=7, padding=2)
n = {k: len(v) for k, v in acc.items()}
ax.set_xticks(x); ax.set_xticklabels([f"{'Conventional' if g == 'conventional' else 'AI (UVDoc)'} geometry\n{s} sheet (n={n[(g, s, 'ours')]})" for g, s in groups], fontsize=8)
ax.set_ylim(50, 102); ax.set_ylabel("Bubble accuracy (%, 500 bubbles/sheet)")
ax.set_title("Combined artifacts: deblur -> geometry -> illumination -> reader", fontsize=10)
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_combo_accuracy.png"), dpi=200); plt.close()


def overlay(binary, grid):
    pred = reader.fill_ratios(binary, grid) >= 0.45
    v = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for q in range(100):
        for j in range(5):
            col = None
            if TRUTH[q, j] and pred[q, j]: col = (0, 170, 0)
            elif TRUTH[q, j]: col = (0, 0, 255)
            elif pred[q, j]: col = (0, 140, 255)
            if col:
                x, y = grid[q, j]; cv2.rectangle(v, (int(x) - 14, int(y) - 10), (int(x) + 14, int(y) + 10), col, 3)
    return v, int((pred & ~TRUTH).sum()), int((~pred & TRUTH).sum())


def example(name, geo, out, title, ylim=(380, 2560)):
    deb = cv2.imread(os.path.join(P, "1_deblur", name + ".jpg"))
    sheet = cv2.resize(cv2.imread(os.path.join(P, "2_geometry", geo, name + ".jpg")), (1000, 2590), interpolation=cv2.INTER_AREA)
    grid = reader.locate(sheet, cv2.imread(os.path.join(P, "3_illum", geo, name + "__ours.png"), 0))
    reg = (slice(*ylim), slice(40, 680))
    panels = [("1. after deblur", cv2.cvtColor(deb, cv2.COLOR_BGR2RGB), None),
              (f"2. after {geo} geometry", cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)[reg], None)]
    for m, lab, _ in METHODS:
        v, fp, fn = overlay(cv2.imread(os.path.join(P, "3_illum", geo, f"{name}__{m}.png"), 0), grid)
        panels.append((f"3. {lab}\nFP {fp} / FN {fn}", cv2.cvtColor(v, cv2.COLOR_BGR2RGB)[reg], None))
    fig, ax = plt.subplots(1, 5, figsize=(16, 8.6), gridspec_kw={"width_ratios": [1.1, 1, 1, 1, 1]})
    for a, (t, im, _) in zip(ax, panels):
        a.imshow(im); a.set_title(t, fontsize=10); a.axis("off")
    fig.suptitle(title + "   (green: read correctly, red: missed mark, orange: blank read as filled)", fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, out), dpi=110); plt.close()


example("tilt_shadow_blur_02", "ai", "fig_combo_example.png", "tilt + shadow + motion blur (tilt_shadow_blur_02, AI geometry)")
example("bend_shadow_01", "conventional", "fig_combo_failure.png", "bent sheet + shadow (bend_shadow_01, conventional geometry): misses come from the grid, not the binarization")
print("figures in", OUT)
