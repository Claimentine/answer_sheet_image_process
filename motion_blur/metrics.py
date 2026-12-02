import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio

# Answer key of the marked sheet, questions 1-60 (61-100 are blank)
ANSWER_KEY = (["A"] * 10 + ["B", "C"] * 5 + ["A", "B", "C", "D", "E"] * 2 + ["B"] * 10 +
              ["AD", "BC", "AD", "BC", "AB", "CD", "BC", "DE", "AE", "BE",
               "C", "", "B", "", "C", "", "B", "", "A", "D"])
TRUTH = np.array([[opt in ans for opt in "ABCDE"] for ans in ANSWER_KEY])


def accuracy(filled, truth=TRUTH):
    """Share of questions where all five options are read correctly."""
    return float(np.mean(np.all(filled == truth, axis=1)))


def mark_errors(filled, truth=TRUTH):
    """(missed marks, false marks)"""
    return int(np.sum(truth & ~filled)), int(np.sum(filled & ~truth))


def psnr(img, ref):
    """PSNR in dB on grey images, both float in 0-1."""
    a = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    return float(peak_signal_noise_ratio(b, a, data_range=1.0))
