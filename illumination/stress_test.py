"""Synthetic stress test on one clean, filled photo: stronger and harder
shadows, plus sensor noise, to separate the parts of the modification.
Usage: python stress_test.py photo.jpg truth.csv"""
import sys, csv, os, cv2, numpy as np
import illum, reader
from evaluate import load_truth, score

rng = np.random.default_rng(0)
noisy = lambda im, s: np.clip(im + rng.normal(0, s, im.shape), 0, 255).astype(np.uint8)
METHODS = {
    "Otsu": illum.otsu_binarize,
    "Sauvola": illum.sauvola_binarize,
    "+red": lambda im: illum.modified_binarize(im, use_norm=False),
    "+norm": lambda im: illum.modified_binarize(im, use_red=False),
    "+red+norm (ours)": illum.modified_binarize,
}
try:
    import degan
    if os.path.exists(degan.WEIGHTS):
        METHODS["DE-GAN"] = degan.degan_binarize
except ImportError:
    pass


def conditions(s):
    return [
        ("clean", s),
        ("gradient 0.6", illum.add_gradient(s, 0.6)),
        ("gradient 0.85 + noise", noisy(illum.add_gradient(s, 0.85), 6)),
        ("local 0.55 soft", illum.add_local_shadow(s, 0.55, (0.35, 0.45), 0.35)),
        ("local 0.85 hard", illum.add_local_shadow(s, 0.85, (0.35, 0.45), 0.35, softness=3)),
        ("half 0.65 soft", illum.add_shadow(s, 0.65, 0.5)),
        ("half 0.90 soft", illum.add_shadow(s, 0.90, 0.5)),
        ("half 0.90 hard", illum.add_shadow(s, 0.90, 0.5, softness=3)),
        ("half 0.90 + noise", noisy(illum.add_shadow(s, 0.90, 0.5), 6)),
    ]


def main(photo, truth_csv, methods=None):
    methods = methods or METHODS
    truth = load_truth(truth_csv)
    s = illum.crop_sheet(cv2.imread(photo))
    rows = reader.locate(s)
    out = []
    print(f"{'condition':24s} {'index':>6s}  " + "".join(f"{m[:20]:>22s}" for m in methods) + "    (FP/FN, accuracy)")
    for name, im in conditions(s):
        idx = illum.nonuniformity_index(im); cells = []
        for m, f in methods.items():
            a, fp, fn = score(reader.fill_ratios(f(im), rows) >= 0.45, truth)
            cells.append(f"{fp}/{fn} {a*100:.1f}%"); out.append([name, round(idx, 2), m, fp, fn, a])
        print(f"{name:24s} {idx:6.2f}  " + "".join(f"{c:>22s}" for c in cells), flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/stress_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "index", "method", "FP", "FN", "accuracy"]); w.writerows(out)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
