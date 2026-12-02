"""Controlled geometric-distortion test with exact ground truth.

A rectified real sheet is used as a flat texture and re-photographed by a virtual
pinhole camera (random in-plane rotation over 360 deg, tilt up to 45 deg, translation)
over a desk-coloured background. The known texture->image homography gives ground truth
for the corners, the dominant row direction, and the end-to-end rectification residual.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import geom

IMG_W, IMG_H, FOCAL = 3024, 4032, 3000.0
PX_PER_IN = geom.OUT_W / 4.25


def rodrigues(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    return cv2.Rodrigues(axis * ang)[0]


def render(texture, tilt_deg, rng, bg=(96, 101, 99)):
    """Returns (image, H_tex2img) or None if the sheet leaves the frame."""
    th, tw = texture.shape[:2]
    K = np.array([[FOCAL, 0, IMG_W / 2], [0, FOCAL, IMG_H / 2], [0, 0, 1.0]])
    gamma = rng.uniform(0, 2 * np.pi)
    phi = rng.uniform(0, 2 * np.pi)
    R = rodrigues([0, 0, 1], gamma) @ rodrigues([np.cos(phi), np.sin(phi), 0], np.deg2rad(tilt_deg))
    Z = FOCAL * 11.0 / (0.62 * IMG_H)
    t = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.2, 1.2), Z])
    # texture pixel -> sheet plane (inches, centred)
    T = np.array([[1 / PX_PER_IN, 0, -tw / 2 / PX_PER_IN], [0, 1 / PX_PER_IN, -th / 2 / PX_PER_IN], [0, 0, 1.0]])
    Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ T
    corners = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    c_img = cv2.perspectiveTransform(corners[None], Hm)[0]
    if (c_img < 25).any() or (c_img[:, 0] > IMG_W - 25).any() or (c_img[:, 1] > IMG_H - 25).any():
        return None
    # desk-coloured background with a gentle gradient and noise
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    grad = 1.0 + 0.10 * ((xx / IMG_W - 0.5) * rng.uniform(-1, 1) + (yy / IMG_H - 0.5) * rng.uniform(-1, 1))
    img = (np.array(bg, np.float32)[None, None, :] * grad[..., None]).astype(np.uint8)
    warped = cv2.warpPerspective(texture, Hm, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
    cover = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), Hm, (IMG_W, IMG_H), flags=cv2.INTER_NEAREST)
    # the texture's own clipped corner is desk in the source; keep it as desk
    img[cover > 0] = warped[cover > 0]
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    return img, Hm, c_img


def fold90(a):
    return (a + 45.0) % 90.0 - 45.0


def evaluate(texture, tilts=(0, 10, 20, 30, 45), n_per=20, seed=0):
    rng = np.random.default_rng(seed)
    tw, th = texture.shape[1], texture.shape[0]
    gu, gv = np.meshgrid(np.linspace(30, tw - 30, 9), np.linspace(30, th - 30, 24))
    grid = np.c_[gu.ravel(), gv.ravel()].astype(np.float64)
    rows = []
    for tilt in tilts:
        done = 0
        while done < n_per:
            out = render(texture, tilt, rng)
            if out is None:
                continue
            img, Hm, c_gt = out
            done += 1
            # ground-truth row direction at the sheet centre (image coords, y down)
            p = cv2.perspectiveTransform(np.float32([[[tw / 2 - 100, th / 2], [tw / 2 + 100, th / 2]]]), Hm)[0]
            gt_dir = np.degrees(np.arctan2(*(p[1] - p[0])[::-1]))
            r = geom.correct_geometry(img)
            rec = dict(tilt=tilt, ok=r is not None)
            if r is not None:
                est = fold90(r.angle)
                rec["hough_err"] = float(abs(fold90(est - fold90(gt_dir))))
                rec["corner_err"] = float(np.linalg.norm(r.corners - c_gt, axis=1).mean())
                for tag, Hx in (("full", r.H_full), ("rot", r.H_rot)):
                    g2 = cv2.perspectiveTransform(grid[None].astype(np.float32), (Hx @ Hm))[0]
                    rec["resid_" + tag] = float(np.sqrt(((g2 - grid) ** 2).sum(1).mean()))
            rows.append(rec)
    return rows


if __name__ == "__main__":
    import csv
    tex_path = sys.argv[1]
    out_csv = sys.argv[2]
    tex = cv2.imread(tex_path)
    rows = evaluate(tex)
    keys = ["tilt", "ok", "hough_err", "corner_err", "resid_full", "resid_rot"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    for tilt in sorted({r["tilt"] for r in rows}):
        sel = [r for r in rows if r["tilt"] == tilt]
        ok = [r for r in sel if r["ok"]]
        f = lambda k: np.median([r[k] for r in ok]) if ok else float("nan")
        print("tilt %2d: detected %d/%d | hough err med %.2f deg | corner err med %.1f px | residual full med %.1f px, rot-only med %.1f px"
              % (tilt, len(ok), len(sel), f("hough_err"), f("corner_err"), f("resid_full"), f("resid_rot")))
