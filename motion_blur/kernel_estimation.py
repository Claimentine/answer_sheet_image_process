import numpy as np
import cv2


def cepstrum(gray):
    """Cepstrum of a grey image: inverse FFT of the log spectrum."""
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))             # reduce edge effects
    spectrum = np.abs(np.fft.fft2((gray - gray.mean()) * window))
    return np.fft.fftshift(np.real(np.fft.ifft2(np.log(spectrum + 1e-3))))


def row_pitch(gray, lo=15, hi=60):
    """Distance between answer rows, from the strongest vertical period of the image."""
    profile = gray.mean(axis=1)
    profile = profile - cv2.GaussianBlur(profile.reshape(-1, 1), (0, 0), hi).ravel()
    power = np.abs(np.fft.rfft(profile * np.hanning(len(profile))))
    periods = len(profile) / np.maximum(np.arange(len(power)), 1)
    keep = (periods >= lo) & (periods <= hi)
    return float(periods[keep][np.argmax(power[keep])])


def estimate_psf(img, max_length=80, crop=1024):
    """Estimate (length, angle) of a linear motion blur.

    A linear blur of length L leaves a strong negative dip in the cepstrum,
    at distance L from the centre, along the blur direction.
    The answer rows repeat vertically and leave a similar dip at the row distance,
    so that spot (and twice that distance) is ignored.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    s = min(crop, h, w)
    gray = gray[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]   # centre of the photo

    cep = cepstrum(gray)
    c = s // 2
    yy, xx = np.mgrid[-c:s - c, -c:s - c]
    r = np.hypot(xx, yy)
    angle = np.degrees(np.arctan2(-yy, xx)) % 180
    cep[(r < 3) | (r > max_length)] = 0                          # ignore the centre and far region

    p = row_pitch(gray)
    near_vertical = np.abs(angle - 90) < 12
    for k in (1, 2):
        cep[near_vertical & (np.abs(r - k * p) < 4)] = 0          # ignore the row spacing

    y, x = np.unravel_index(np.argmin(cep), cep.shape)
    dx, dy = x - c, y - c
    length = float(np.hypot(dx, dy))
    angle = float(np.degrees(np.arctan2(-dy, dx)) % 180)
    return length, angle
