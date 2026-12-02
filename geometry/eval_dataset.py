"""Evaluate geometry methods on one split of dataset/manifest.csv, scored by the bubble reader.

Usage:  python geometry/eval_dataset.py dev
        python geometry/eval_dataset.py test      (run once, after all tuning is done)

Methods: contour (v1), features (SIFT registration), auto (v2 = contour, features as fallback).
A photo is "read exactly" when every bubble's selected / not-selected state matches the
ground truth (all 100 questions) and, for filled sheets, the 9-digit ID is correct.
Writes geometry/results/dataset_<split>.csv.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "omr"))
import geom
import omr
import robust

DATA = os.path.join(HERE, "..", "dataset")
RECT = os.path.join(HERE, "results", "rectified", "IMG_%d_full.png")
ID_TRUE = "619042100"
METHODS = ("contour", "features", "auto")


def main(split):
    tpl = omr.build_template([cv2.imread(RECT % n) for n in (9513, 9514, 9515, 9516, 9517)])
    gt = omr.read_sheet(cv2.imread(RECT % 9522), tpl).state == omr.FILLED  # team-verified reading
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"), encoding="utf-8")) if r["split"] == split]
    out = []
    for r in rows:
        bgr, _ = geom.load_image(os.path.join(DATA, r["file"]))
        blank = r["sheet"] == "blank"
        truth = np.zeros_like(gt) if blank else gt
        cache = {}
        for name in METHODS:
            t0 = time.perf_counter()
            if name == "contour":
                res = robust.correct_by_contour(bgr)
                cache["contour"] = (res, time.perf_counter() - t0)
            elif name == "features":
                res = robust.correct_by_features(bgr)
                cache["features"] = (res, time.perf_counter() - t0)
            else:  # same decision rule as robust.correct_geometry_v2, reusing the two results
                (a, ta), (b, tb) = cache["contour"], cache["features"]
                if a is not None and a.ok:
                    res, dt = a, ta
                else:
                    cands = [c for c in (a, b) if c is not None]
                    res = b if (b is not None and b.ok) else (max(cands, key=lambda c: (c.check["ncc"], c.check["marks"])) if cands else None)
                    dt = ta + tb
            if name != "auto":
                dt = cache[name][1]
            rec = dict(image=r["image"], background=r["background"], sheet=r["sheet"], method=name,
                       runtime_s=round(dt, 2), used="", check_ok=0, marks=0, ncc=0.0,
                       read_exact=0, question_acc=0.0, id_digit_acc="" if blank else 0.0)
            if res is not None:
                rd = omr.read_sheet(res.full, tpl)
                sel = rd.state == omr.FILLED
                qacc = float((sel == truth).all(1).mean())
                if blank:
                    id_ok = not (rd.id_state == omr.FILLED).any()
                else:
                    ids = rd.id_string()
                    id_ok = ids == ID_TRUE
                    rec["id_digit_acc"] = round(float(np.mean([x == y for x, y in zip(ids, ID_TRUE)])), 3)
                rec.update(used=res.method, check_ok=int(res.ok), marks=res.check["marks"], ncc=res.check["ncc"],
                           question_acc=round(qacc, 3), read_exact=int(qacc == 1.0 and id_ok))
            out.append(rec)
        print(r["image"], r["background"], " | ".join(
            "%s: exact=%d check=%d m=%2d ncc=%.2f q=%.2f" % (o["method"][:4], o["read_exact"], o["check_ok"], o["marks"], o["ncc"], o["question_acc"])
            for o in out[-3:]), flush=True)

    path = os.path.join(HERE, "results", "dataset_%s.csv" % split)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    print("\n=== %s split: photos read exactly ===" % split)
    bgs = sorted({r["background"] for r in rows})
    print("%-13s %3s " % ("background", "n") + " ".join("%-10s" % m for m in METHODS))
    for bg in bgs + ["ALL"]:
        sel = [o for o in out if bg in ("ALL", o["background"])]
        n = len(sel) // len(METHODS)
        print("%-13s %3d " % (bg, n) + " ".join("%-10s" % ("%d/%d" % (sum(o["read_exact"] for o in sel if o["method"] == m), n)) for m in METHODS))
    print("\nmean question accuracy / ID digit accuracy (filled) / median runtime")
    for m in METHODS:
        s = [o for o in out if o["method"] == m]
        ids = [o["id_digit_acc"] for o in s if o["id_digit_acc"] != ""]
        print("  %-9s %.3f / %.3f / %.2f s" % (m, np.mean([o["question_acc"] for o in s]), np.mean(ids), np.median([o["runtime_s"] for o in s])))
    print("self-check vs outcome (all methods): " + ", ".join(
        "check=%d exact=%d: %d" % (c, e, sum(o["check_ok"] == c and o["read_exact"] == e for o in out)) for c in (1, 0) for e in (1, 0)))


if __name__ == "__main__":
    main(sys.argv[1])
