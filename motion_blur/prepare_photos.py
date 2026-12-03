"""Make phone photos consistent without removing any degradation.

For each photo:
  1. find the sheet (bright, low-saturation region)
  2. rotate by a multiple of 90 degrees so the sheet stands upright, header on top
  3. crop to the sheet with a margin, so some background is kept

Tilt, bending, shadows and blur are left untouched.

Run:  python prepare_photos.py  input_folder  output_folder
"""
import os
import sys
import glob
import numpy as np
import cv2

MARGIN = 0.08          # extra space around the sheet, as a share of its size


def sheet_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    paper = (hsv[..., 1] < 70) & (hsv[..., 2] > 80)
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 160)) & (hsv[..., 1] > 60)
    m = (paper | red).astype(np.uint8) * 255
    k = max(img.shape[:2]) // 100
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    # the sheet is the region with the most red print (a gray floor or wall has none)
    red_count = np.bincount(lab[red], minlength=n)
    best = 1 + np.argmax(red_count[1:])
    return (lab == best).astype(np.uint8)


def timing_marks_on_left(img, mask):
    """The column of black timing marks runs along the sheet's left edge."""
    x, y, w, h = cv2.boundingRect(mask)
    gray = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    dark = (gray < 80) & (mask[y:y + h, x:x + w] > 0)
    cols = dark.sum(axis=0)
    third = w // 3
    return cols[:third].sum() > cols[-third:].sum()


def upright(img):
    """Rotate by 0/90/180/270 so the sheet is portrait with the timing marks on the left."""
    best = None
    for k in range(4):
        r = np.rot90(img, k).copy()
        mask = sheet_mask(cv2.resize(r, None, fx=0.25, fy=0.25))
        x, y, w, h = cv2.boundingRect(mask)
        portrait = h > w
        left = timing_marks_on_left(cv2.resize(r, None, fx=0.25, fy=0.25), mask)
        if portrait and left:
            return r
        if portrait and best is None:
            best = r
    return best if best is not None else img


def crop(img):
    small = cv2.resize(img, None, fx=0.25, fy=0.25)
    x, y, w, h = [4 * v for v in cv2.boundingRect(sheet_mask(small))]
    mx, my = int(MARGIN * w), int(MARGIN * h)
    H, W = img.shape[:2]
    return img[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.jpeg")))
    for p in paths:
        out = crop(upright(cv2.imread(p)))
        cv2.imwrite(os.path.join(dst, os.path.basename(p)), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(os.path.basename(p), out.shape[:2])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
