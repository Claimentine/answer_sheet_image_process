"""Learning-based method: DE-GAN (Souibgui & Kessentini, TPAMI 2022).
Official code: https://github.com/dali92002/DE-GAN (models/models.py, used
unchanged). This wrapper only adapts the original enhance.py to our pipeline
(newer TensorFlow, numpy in/out, ink = 0 output).

Weights: download from the link in the DE-GAN README and put
binarization_generator_weights.h5 in  omr_illum/weights/
"""
import os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEGAN_DIR = os.environ.get("DEGAN_DIR", os.path.join(HERE, "DE-GAN"))
WEIGHTS = os.environ.get("DEGAN_WEIGHTS",
                         os.path.join(HERE, "weights", "binarization_generator_weights.h5"))
FINETUNED = os.path.join(HERE, "weights", "degan_finetuned.weights.h5")
_models = {}


def _load(weights=None):
    weights = weights or WEIGHTS
    if weights not in _models:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        sys.path.insert(0, DEGAN_DIR)
        from models.models import generator_model
        m = generator_model(biggest_layer=1024)
        m.load_weights(weights)
        _models[weights] = m
    return _models[weights]


def degan_binarize(bgr, use_red=False, thresh=0.95, batch=16, weights=None):
    """Same steps as the original enhance.py: grayscale in [0,1], pad with
    white to a multiple of 256, predict 256x256 tiles, threshold at 0.95.
    use_red=True feeds the red channel instead of gray (our dropout idea)."""
    model = _load(weights)
    ch = bgr[:, :, 2] if use_red else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img = ch.astype(np.float32) / 255.0
    H, W = img.shape
    h, w = (H // 256 + 1) * 256, (W // 256 + 1) * 256
    pad = np.ones((h, w), np.float32)
    pad[:H, :W] = img
    tiles = pad.reshape(h // 256, 256, w // 256, 256).transpose(0, 2, 1, 3).reshape(-1, 256, 256, 1)
    pred = model.predict(tiles, batch_size=batch, verbose=0)
    out = pred.reshape(h // 256, w // 256, 256, 256).transpose(0, 2, 1, 3).reshape(h, w)[:H, :W]
    return np.where(out > thresh, 255, 0).astype(np.uint8)


if __name__ == "__main__":            # quick check: python degan.py photo.jpg
    import illum
    sheet = illum.crop_sheet(cv2.imread(sys.argv[1]))
    os.makedirs("results", exist_ok=True)
    name = os.path.splitext(os.path.basename(sys.argv[1]))[0]
    cv2.imwrite(f"results/{name}__DE-GAN.png", degan_binarize(sheet))
    print("saved", f"results/{name}__DE-GAN.png")


def degan_finetuned_binarize(bgr, thresh=0.95):
    """DE-GAN fine-tuned on our blank card (finetune_degan.py). The
    threshold 0.95 was chosen on synthetic validation sheets (blank card +
    synthetic marks), not on the test photos; it equals the original 0.95."""
    return degan_binarize(bgr, thresh=thresh, weights=FINETUNED)
