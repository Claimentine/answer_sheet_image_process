"""Evaluate every photo in a folder tree and summarize.

Folder layout (one sub-folder per lighting level):
    photos/
      uniform/   *.jpg
      lamp/      *.jpg
      local/     *.jpg
      half/      *.jpg
    truth.csv            (question,answer[,note])  same card in all photos

Usage:  python run_all.py photos truth.csv [--synthetic]
Writes results/summary.csv, results/accuracy_vs_index.png, and prints a
table (mean accuracy, FP, FN per method and level)."""
import sys, os, glob, csv, time
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import illum, reader
from compare import METHODS
from evaluate import load_truth, score

LEVELS = ["uniform", "dim", "lamp", "local", "half"]


def main(root, truth_csv, synthetic=False):
    truth = load_truth(truth_csv)
    names = [m.split("\n")[0] for m in METHODS]
    rows_out = []
    files = []
    for lvl in sorted(os.listdir(root)):
        d = os.path.join(root, lvl)
        if os.path.isdir(d):
            for p in sorted(glob.glob(os.path.join(d, "*"))):
                if p.lower().endswith((".jpg", ".jpeg", ".png", ".heic")):
                    files.append((lvl, p))
    for lvl, p in files:
        sheet = illum.crop_sheet(cv2.imread(p))
        rows = reader.locate(sheet)          # bubble grid, registered to the reference
        variants = [(lvl, sheet)]
        if synthetic and lvl == "uniform":
            variants += [("syn_lamp", illum.add_gradient(sheet, 0.6)),
                         ("syn_local", illum.add_local_shadow(sheet, 0.55, (0.35, 0.45), 0.35)),
                         ("syn_half", illum.add_shadow(sheet, 0.65, 0.5))]
        for cond, im in variants:
            idx = illum.nonuniformity_index(im)
            for m, f in METHODS.items():
                t0 = time.time(); b = f(im); dt = time.time() - t0
                acc, fp, fn = score(reader.fill_ratios(b, rows) >= 0.45, truth)
                rows_out.append(dict(file=os.path.basename(p), level=cond, index=round(idx, 3),
                                     method=m.split("\n")[0], accuracy=acc, FP=fp, FN=fn, seconds=round(dt, 2)))
        print(f"done {lvl}/{os.path.basename(p)}  index {illum.nonuniformity_index(sheet):.2f}")
    os.makedirs("results", exist_ok=True)
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
    # table
    conds = [c for c in LEVELS + ["syn_lamp", "syn_local", "syn_half"] if any(r["level"] == c for r in rows_out)]
    print(f"\n{'level':10s} {'n':>3s} {'index':>6s}  " + "  ".join(f"{n[:24]:>24s}" for n in names))
    for c in conds:
        sub = [r for r in rows_out if r["level"] == c]
        n = len({r['file'] for r in sub}); idx = np.mean([r["index"] for r in sub])
        cells = []
        for m in names:
            s = [r for r in sub if r["method"] == m]
            cells.append(f"{100*np.mean([r['accuracy'] for r in s]):6.2f}% FP{np.mean([r['FP'] for r in s]):5.1f} FN{np.mean([r['FN'] for r in s]):4.1f}")
        print(f"{c:10s} {n:3d} {idx:6.2f}  " + "  ".join(f"{x:>24s}" for x in cells))
    # plot: error rate vs non-uniformity index
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in names:
        s = sorted([r for r in rows_out if r["method"] == m], key=lambda r: r["index"])
        x = [r["index"] for r in s]
        ax[0].plot(x, [r["FP"] for r in s], "o-", ms=3, label=m)
        ax[1].plot(x, [r["FN"] for r in s], "o-", ms=3, label=m)
    for a, t in zip(ax, ["False positives (blank read as filled)", "False negatives (mark missed)"]):
        a.set_xlabel("Illumination non-uniformity index"); a.set_ylabel("bubbles per sheet (of 500)")
        a.set_title(t, fontsize=10); a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("results/accuracy_vs_index.png", dpi=130)
    print("\nsaved results/summary.csv and results/accuracy_vs_index.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--synthetic" in sys.argv)
