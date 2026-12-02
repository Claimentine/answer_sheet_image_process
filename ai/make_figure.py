"""Figure: bent sheets - input | conventional (feature homography) | learning-based (hybrid).
Run after ai/eval_ai.py test. Overlay: green = read as filled, orange = improper."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "geometry"))
sys.path.insert(0, os.path.join(ROOT, "omr"))
import geom  # noqa: E402
import omr  # noqa: E402

RECT = os.path.join(ROOT, "geometry", "results", "rectified", "IMG_%d_full.png")
tpl = omr.build_template([cv2.imread(RECT % n) for n in (9513, 9514, 9515, 9516, 9517)])
gt = omr.read_sheet(cv2.imread(RECT % 9522), tpl).state == omr.FILLED
H = 900
groups = []
for bg, n in (("wood_desk", 9712), ("whiteboard", 9697), ("whiteboard", 9699), ("whiteboard", 9695)):
    bgr, _ = geom.load_image(os.path.join(ROOT, "dataset", bg, "IMG_%d.HEIC" % n))
    s = H / bgr.shape[0]
    cols = [cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)]
    labels = ["input %d" % n]
    for method, name in (("conv-features", "conventional"), ("ai-hybrid-noreg", "AI hybrid")):
        img = cv2.imread(os.path.join(HERE, "results", "rectified", method, "%d.jpg" % n))
        rd = omr.read_sheet(img, tpl, refine_rows=True)
        found = int(((rd.state == omr.FILLED) & gt).sum())
        cols.append(cv2.resize(omr.draw(img, rd), (int(H * img.shape[1] / img.shape[0]), H), interpolation=cv2.INTER_AREA))
        labels.append("%s %d/%d, ID %s" % (name, found, gt.sum(), "ok" if rd.id_string() == "619042100" else "wrong"))
    tiles = []
    for c, t in zip(cols, labels):
        w = max(c.shape[1], 400)
        c = cv2.copyMakeBorder(c, 44, 0, (w - c.shape[1]) // 2, w - c.shape[1] - (w - c.shape[1]) // 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(c, t, (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        tiles += [c, np.full((H + 44, 10, 3), 255, np.uint8)]
    groups.append(np.hstack(tiles))
w = max(g.shape[1] for g in groups)
groups = [cv2.copyMakeBorder(g, 0, 0, 0, w - g.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for g in groups]
sep = np.full((groups[0].shape[0], 40, 3), 90, np.uint8)
rows = [np.hstack([groups[0], sep, groups[1]]), np.hstack([groups[2], sep, groups[3]])]
out = os.path.join(HERE, "results", "fig_bend_comparison.jpg")
cv2.imwrite(out, np.vstack([rows[0], np.full((20, rows[0].shape[1], 3), 90, np.uint8), rows[1]]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved", out)
