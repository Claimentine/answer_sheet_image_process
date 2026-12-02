"""Add the dev/test column to manifest.csv (deterministic).

gray_desk was used to develop the pipeline (template, thresholds), so it is all 'dev'.
Each new background is split in half at random with a fixed seed; with an odd count the
extra image goes to 'test'. The split is by file only - nothing is moved.
"""
import csv
import os
import random

SEED = 253
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.csv")
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
split = {}
for bg in sorted({r["background"] for r in rows}):
    names = sorted(r["image"] for r in rows if r["background"] == bg)
    if bg == "gray_desk":
        split.update({n: "dev" for n in names})
        continue
    dev = set(random.Random("%d-%s" % (SEED, bg)).sample(names, len(names) // 2))
    split.update({n: ("dev" if n in dev else "test") for n in names})
fields = [f for f in rows[0] if f != "split"]
fields.insert(3, "split")
for r in rows:
    r["split"] = split[r["image"]]
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()
    w.writerows(rows)
for bg in sorted({r["background"] for r in rows}):
    for s in ("dev", "test"):
        names = [r["image"] for r in rows if r["background"] == bg and r["split"] == s]
        print("%-13s %-4s %2d  %s" % (bg, s, len(names), " ".join(names)))
print("total dev %d | test %d" % (sum(r["split"] == "dev" for r in rows), sum(r["split"] == "test" for r in rows)))
