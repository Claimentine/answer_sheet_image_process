import numpy as np
import cv2


def motion_psf(length, angle):
    """Linear motion-blur kernel: a line of `length` px at `angle` degrees (0 = horizontal)."""
    ss = 9                                          # draw 9x larger, then shrink (smooth diagonal lines)
    size = int(np.ceil(length)) // 2 * 2 + 3
    big = np.zeros((size * ss, size * ss), np.float32)
    c = (size * ss - 1) / 2
    t = np.deg2rad(angle)
    dx = np.cos(t) * (length - 1) * ss / 2
    dy = -np.sin(t) * (length - 1) * ss / 2
    cv2.line(big, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, ss, cv2.LINE_AA)
    psf = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return psf / psf.sum()


def add_blur(img, psf, noise=0.01, seed=0):
    """Blur an image (float, 0-1), add Gaussian noise, and round to 8 bits like a real photo."""
    out = cv2.filter2D(img, -1, psf, borderType=cv2.BORDER_REFLECT)
    out = out + np.random.default_rng(seed).normal(0, noise, out.shape)
    return (np.round(np.clip(out, 0, 1) * 255) / 255).astype(np.float32)
