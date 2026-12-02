"""Fine-tune the pretrained DE-GAN binarization generator on our answer sheet.

No photo of the filled test card is used. Training pairs are built from
photos of the BLANK card:
  input  = blank photo + synthetic pencil marks (random strength, size,
           partial fills) + random synthetic shadow + noise, grayscale
  target = timing marks + the synthetic marks only (red print is background)
Usage: python finetune_degan.py train_blank_dir [steps]
Writes weights/degan_finetuned.h5"""
import os, sys, glob, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, cv2, tensorflow as tf
import illum, reader, degan

rng = np.random.default_rng(0)


def load_blanks(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
        s = illum.crop_sheet(cv2.imread(p))
        b = illum.modified_binarize(s)
        rows = reader.row_centers(b)
        if len(rows) == 50:
            timing = np.zeros(b.shape, bool); timing[:, :90] = b[:, :90] == 0
            out.append((s, rows, timing))
    return out


def add_marks(sheet, rows, region=None):
    """Paint pencil-like marks on random bubbles; return image and mark mask.
    Each mark is drawn in a small local window (fast). region=(y0,y1,x0,x1)
    limits marks to bubbles inside the training tile."""
    img = sheet.astype(np.float32); mask = np.zeros(sheet.shape[:2], np.float32)
    for c, xs in reader.COLS.items():
        for y in rows:
            if rng.random() < 0.55:
                continue
            x = xs[rng.integers(5)]
            if region and not (region[0] - 20 < y < region[1] + 20 and region[2] - 30 < x < region[3] + 30):
                continue
            w, h = rng.integers(10, 15), rng.integers(6, 10)
            frac = 1.0 if rng.random() < 0.8 else rng.uniform(0.4, 0.7)  # partial fill
            y0, x0 = int(y) - 20, int(x) - 25                             # local window
            m = np.zeros((40, 50), np.float32)
            cv2.ellipse(m, (int(25 - w * (1 - frac)), 20), (int(w * frac), int(h)),
                        rng.uniform(-10, 10), 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (5, 5), 0)
            darkness = rng.uniform(0.25, 0.75)       # 0.75 ~ light mark
            tex = 1 + rng.normal(0, 0.12, m.shape)   # graphite texture
            sl = (slice(y0, y0 + 40), slice(x0, x0 + 50))
            img[sl] *= (1 - m * (1 - darkness * tex))[..., None]
            mask[sl] = np.maximum(mask[sl], m)
    return np.clip(img, 0, 255).astype(np.uint8), mask > 0.5


def light_mask(h, w):
    """Random illumination field, computed at 1/8 size and upsampled (fast)."""
    sh, sw = h // 8, w // 8
    white = np.full((sh, sw, 3), 255, np.uint8)
    k = rng.integers(4); s = rng.uniform(0.3, 0.85); soft = max(1, int(rng.choice([3, 15, 40]) / 8))
    if k == 0:
        lit = illum.add_gradient(white, s, ["left", "right", "top"][rng.integers(3)])
    elif k == 1:
        lit = illum.add_local_shadow(white, s, (rng.uniform(.2, .8), rng.uniform(.2, .8)),
                                     rng.uniform(.15, .4), softness=soft)
    elif k == 2:
        lit = illum.add_shadow(white, s, rng.uniform(.3, .7), softness=soft,
                               side=["bottom", "top", "left", "right"][rng.integers(4)])
    else:
        lit = white
    return cv2.resize(lit[:, :, 0].astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)


def add_light(img, lm=None):
    lm = light_mask(*img.shape[:2]) if lm is None else lm
    out = img * lm[..., None] * rng.uniform(0.8, 1.1)
    out = out + rng.normal(0, rng.uniform(0, 6), img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def batch(blanks, n=8):
    X, Y = [], []
    for _ in range(n):
        s, rows, timing = blanks[rng.integers(len(blanks))]
        y0 = int(rng.integers(max(1, int(rows[0]) - 120), int(rows[-1]) - 136))
        x0 = int(rng.integers(0, 1000 - 256))
        img, mk = add_marks(s, rows, region=(y0, y0 + 256, x0, x0 + 256))
        lm = light_mask(*s.shape[:2])
        tile = add_light(img[y0:y0 + 256, x0:x0 + 256], lm[y0:y0 + 256, x0:x0 + 256])
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        tgt = np.where(mk | timing, 0.0, 1.0)[y0:y0 + 256, x0:x0 + 256].astype(np.float32)
        X.append(gray[..., None]); Y.append(tgt[..., None])
    return np.array(X), np.array(Y)


def train(folder, steps=250, out="weights/degan_finetuned.weights.h5", log_every=10):
    """Fine-tune a fresh copy of the pretrained generator (the cached
    pretrained model in degan.py is left untouched)."""
    sys.path.insert(0, degan.DEGAN_DIR)
    from models.models import generator_model
    blanks = load_blanks(folder); print("blank photos:", len(blanks), flush=True)
    m = generator_model(biggest_layer=1024)
    m.load_weights(degan.WEIGHTS)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="binary_crossentropy")
    t0 = time.time()
    for i in range(1, steps + 1):
        X, Y = batch(blanks)
        loss = m.train_on_batch(X, Y)
        if i % log_every == 0 or i == steps:
            print(f"step {i}/{steps} loss {float(np.mean(loss)):.4f} {time.time()-t0:.0f}s", flush=True)
        if i % 50 == 0 or i == steps:
            m.save_weights(out)
    degan._models.pop(os.path.abspath(out), None); degan._models.pop(out, None)
    print("saved", out, flush=True)
    return m


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250)
