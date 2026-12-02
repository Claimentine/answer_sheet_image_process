"""Accuracy of each binarization method against the ground truth.
Usage: python evaluate.py photo.jpg truth.csv [--synthetic]"""
import sys, csv, cv2, numpy as np
import illum, reader
from compare import METHODS


def load_truth(path):
    t = np.zeros((100, 5), bool)
    for row in csv.DictReader(open(path)):
        if row["answer"]:
            t[int(row["question"]) - 1, "ABCDE".index(row["answer"])] = True
    return t


def score(pred_fill, truth):
    fp = int((pred_fill & ~truth).sum()); fn = int((~pred_fill & truth).sum())
    return 1 - (fp + fn) / truth.size, fp, fn


def evaluate(sheet, truth, rows):
    res = {}
    for m, f in METHODS.items():
        r = reader.fill_ratios(f(sheet), rows)
        res[m.split("\n")[0]] = score(r >= 0.45, truth)
    return res


if __name__ == "__main__":
    photo, truth_csv = sys.argv[1], sys.argv[2]
    truth = load_truth(truth_csv)
    sheet = illum.crop_sheet(cv2.imread(photo))
    # rows located once on the clean image so only binarization differs
    rows = reader.locate(sheet)
    conds = {"real photo": sheet}
    if "--synthetic" in sys.argv:
        conds["syn gradient"] = illum.add_gradient(sheet, 0.6)
        conds["syn local shadow"] = illum.add_local_shadow(sheet, 0.55, (0.35, 0.45), 0.35)
        conds["syn half shadow"] = illum.add_shadow(sheet, 0.65, 0.5)
    print(f"{'condition':18s} {'index':>5s}  " + "  ".join(f"{m[:22]:>22s}" for m in METHODS and [k.split(chr(10))[0] for k in METHODS]))
    for c, im in conds.items():
        res = evaluate(im, truth, rows)
        idx = illum.nonuniformity_index(im)
        print(f"{c:18s} {idx:5.2f}  " + "  ".join(f"{a*100:6.1f}% FP{fp:3d} FN{fn:3d}" for a, fp, fn in res.values()))
