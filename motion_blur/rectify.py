"""Straighten a photographed answer sheet into a flat, upright rectangle.

Finds the four corners of the sheet and applies a perspective (homography) warp.
The output size matches the sheet in our sharp photos, so the OMR reader works unchanged.
"""
import numpy as np
import cv2

from prepare_photos import sheet_mask

SHEET_W, SHEET_H = 925, 2348        # sheet size (px) in our sharp photos
PAD = 40                            # background kept around the sheet


def corners(mask):
    """Four corners of the sheet outline: top-left, top-right, bottom-right, bottom-left."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    eps = 0.01 * cv2.arcLength(hull, True)
    quad = cv2.approxPolyDP(hull, eps, True)
    while len(quad) > 4:                              # simplify until 4 points remain
        eps *= 1.3
        quad = cv2.approxPolyDP(hull, eps, True)
    if len(quad) < 4:                                 # fall back to the rotated bounding box
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    pts = quad.reshape(-1, 2).astype(np.float32)

    s, d = pts.sum(axis=1), pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def rectify(img, scale=0.25):
    """Warp the sheet to an upright SHEET_W x SHEET_H rectangle (plus PAD on each side)."""
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    src = corners(sheet_mask(small)) / scale
    dst = np.array([[PAD, PAD], [PAD + SHEET_W, PAD], [PAD + SHEET_W, PAD + SHEET_H], [PAD, PAD + SHEET_H]],
                   np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (SHEET_W + 2 * PAD, SHEET_H + 2 * PAD),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
