"""Run the conventional geometric-correction pipeline on the collected answer sheets.

Usage:  python geometry/run_geometry.py            (writes to geometry/results/)

Outputs
  results/rectified/<img>_full.png      Hough rotation + homography (proposed conventional method)
  results/rectified/<img>_rotonly.png   Hough rotation only (ablation)
  results/overview_full.jpg, overview_rotonly.jpg, overview_input.jpg
  results/detection/<img>.jpg           input with detected corners / sheet outline
  results/metrics_real.csv              per-image alignment metrics + runtime
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom
import metrics

DATA = os.path.join(HERE, "..", "dataset", "gray_desk")
OUT = os.path.join(HERE, "results")
for d in ("rectified", "detection"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)


def label(img, text, scale=0.8):
    img = img.copy()
    cv2.putText(img, text, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def montage(tiles, ncol):
    while len(tiles) % ncol:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)])


def main():
    names, res, feats_full, feats_rot, marks_full, timing, inputs = [], {}, {}, {}, {}, {}, []
    for p in geom.list_images(DATA):
        name = os.path.splitext(os.path.basename(p))[0]
        bgr, _ = geom.load_image(p)
        t0 = time.perf_counter()
        r = geom.correct_geometry(bgr)
        timing[name] = time.perf_counter() - t0
        if r is None:
            print(name, "FAILED")
            continue
        names.append(name)
        res[name] = r
        cv2.imwrite(os.path.join(OUT, "rectified", name + "_full.png"), r.full)
        cv2.imwrite(os.path.join(OUT, "rectified", name + "_rotonly.png"), r.rot_only)
        # detection overlay
        vis = bgr.copy()
        lw = max(4, bgr.shape[1] // 400)
        cv2.polylines(vis, [r.corners.astype(np.int32)], True, (0, 255, 0), lw)
        for q, lab, col in zip(r.corners, ["TL", "TR", "BR*", "BL"], [(255, 0, 0), (0, 165, 255), (0, 0, 255), (255, 0, 255)]):
            cv2.circle(vis, tuple(int(v) for v in q), 3 * lw, col, -1)
            cv2.putText(vis, lab, (int(q[0]) + 5 * lw, int(q[1])), cv2.FONT_HERSHEY_SIMPLEX, lw * 0.5, col, lw, cv2.LINE_AA)
        vis = cv2.resize(vis, None, fx=1000 / max(vis.shape[:2]), fy=1000 / max(vis.shape[:2]), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, "detection", name + ".jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        inputs.append(label(cv2.resize(vis, (300, 400)), name[-4:]))
        feats_full[name] = metrics.sift_features(r.full)
        feats_rot[name] = metrics.sift_features(r.rot_only)
        marks_full[name] = metrics.timing_marks(r.full)
        print("%s  hough angle %+6.2f deg   %.2f s" % (name, r.angle, timing[name]))

    # overviews
    for key, tag in (("full", "full"), ("rot_only", "rotonly")):
        tiles = [label(cv2.resize(getattr(res[n], key), (240, 620)), n[-4:]) for n in names]
        cv2.imwrite(os.path.join(OUT, "overview_%s.jpg" % tag), montage(tiles, 8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(OUT, "overview_input.jpg"), montage(inputs, 8), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # metrics
    sc_full = metrics.sheet_alignment_scores(feats_full)
    sc_rot = metrics.sheet_alignment_scores(feats_rot)
    ref, mode, ngood = metrics.build_reference(list(marks_full.values()))
    rows = []
    for n in names:
        dx, dy, miss = metrics.alignment_error(marks_full[n], ref)
        rows.append(dict(
            image=n, hough_angle_deg=round(res[n].angle, 2), runtime_s=round(timing[n], 2),
            feat_disp_median_full_px=round(sc_full[n][0], 2), feat_disp_p90_full_px=round(sc_full[n][1], 2),
            feat_disp_median_rotonly_px=round(sc_rot[n][0], 2),
            mark_dy_rms_px=round(float(np.sqrt((dy ** 2).mean())), 2), mark_dy_max_px=round(float(np.abs(dy).max()), 2),
            mark_dx_rms_px=round(float(np.sqrt((dx ** 2).mean())), 2), marks_missed=miss,
        ))
    with open(os.path.join(OUT, "metrics_real.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    med = lambda k: np.median([r[k] for r in rows])
    print("\nmedian over %d images: feature displacement full %.1f px (p90 %.1f) | rot-only %.1f px | mark dy rms %.1f px | %.2f s/img"
          % (len(rows), med("feat_disp_median_full_px"), med("feat_disp_p90_full_px"), med("feat_disp_median_rotonly_px"),
             med("mark_dy_rms_px"), med("runtime_s")))


if __name__ == "__main__":
    main()
