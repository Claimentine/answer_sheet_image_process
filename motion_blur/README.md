# Motion Blur — Robust OMR (ECE 253, Danni Ma)

Remove motion blur from answer-sheet photos, then read the answers.
Three methods are compared: Wiener filter, Richardson–Lucy (R–L), and Restormer (pre-trained, blind).
Wiener and R–L need the blur kernel; it is either given (synthetic tests) or estimated from the photo.

## Files

| File | What it does |
|---|---|
| `blur.py` | Make a linear motion-blur kernel; add synthetic blur and noise |
| `kernel_estimation.py` | Estimate blur length and direction from a blurred photo (cepstrum) |
| `deblur.py` | Wiener, R–L, Restormer, and `deblur_photo()` for the whole pipeline |
| `omr.py` | Find the bubble grid and read the marks |
| `metrics.py` | Answer key, accuracy, PSNR |
| `prepare_photos.py` | Turn a photo upright and crop it to the sheet (degradations are kept) |
| `rectify.py` | Find the sheet corners and warp it to a flat, upright rectangle |
| `run_synthetic.py` | Synthetic-blur experiment: tuning, testing, kernel estimation, wrong-kernel test |
| `run_real.py` | Real blurred photos: estimate kernel → deblur → straighten → read |
| `tuned_params.json` | K (Wiener) and iterations (R–L) tuned for each blur length |
| `previous_results.csv` | Restormer results on the synthetic set (reused; it has no parameters to tune) |
| `data/` | 10 sharp photos of the marked sheet |
| `results/` | Tables and figures of both experiments (see below) |

## How to run

```
pip install numpy opencv-python scikit-image pandas matplotlib tqdm
python run_synthetic.py     # about 30-40 min on CPU; writes results/ and tuned_params.json
python run_real.py          # put the photos in real/ first
```

- Settings (blur lengths, tuning / test photos, methods) are at the top of each script.
- `run_real.py` uses `tuned_params.json` and `results/threshold.txt` from `run_synthetic.py`.
- Restormer needs `torch` and `einops`; its weights download automatically the first time.
  On a CPU it takes minutes per photo: remove `"restormer"` from `METHODS` in `run_real.py` to skip it.
- The real blurred photos are not in this repository (about 85 MB); download them from the team
  Google Drive into `real/`.

## Data

- 10 sharp, top-down photos of one Scantron ParScore F-289 sheet, No. 2 pencil, questions 1–60 marked
- Photos 0–2 tune the threshold and parameters, photos 3–9 test
- Synthetic blur: 5, 15, 30, 45 px × 0°, 45°, 90°, 135°, Gaussian noise σ = 0.01
- 20 real blurred photos of the same sheet, phone moved during a slow shutter (1/30 to 1/8 s)

## Results

Share of the 60 questions read correctly.

**Synthetic blur** (7 test photos × 4 directions; sharp baseline 99.3%)

| Method | 5 px | 15 px | 30 px | 45 px |
|---|---|---|---|---|
| No deblurring | 98.3 | 94.6 | 79.0 | 28.0 |
| Wiener, true kernel | 99.6 | 99.8 | 98.9 | 98.1 |
| R–L, true kernel | 99.5 | 99.5 | 99.5 | 98.7 |
| Wiener, estimated kernel | 99.6 | 99.8 | 99.0 | 98.0 |
| R–L, estimated kernel | 99.5 | 99.5 | 99.5 | 98.6 |
| Restormer | 99.6 | 99.2 | 95.7 | 88.8 |

**Real blurred photos** (17 photos read by all methods; kernel estimated from each photo)

| No deblurring | Wiener | R–L | Restormer |
|---|---|---|---|
| 66.5 | 74.9 | 77.9 | 72.0 |

Files in `results/`:
- synthetic: `synthetic_results.csv`, `accuracy_by_length.csv`, `accuracy_by_angle.csv`, `summary.csv`,
  `tuning.csv`, `kernel_estimation_error.csv`, `wrong_kernel.csv`, `accuracy_vs_length.png`, `threshold.txt`
- real: `real_summary.csv`, `real_per_photo.csv`, `real_results.csv`, `real_blur_estimates.csv`

## For teammates: using the deblurring step

Copy `deblur.py`, `blur.py`, `kernel_estimation.py` and `tuned_params.json` into your folder.

```python
import cv2
from deblur import deblur_photo

photo = cv2.imread("blurred.jpg")             # uint8 BGR, as from cv2.imread
sharp = deblur_photo(photo, method="rl")      # "wiener", "rl" or "restormer"
```

- Output: same size and type as the input; the blur kernel is estimated from the photo automatically
- Deblurring goes **first**: deblur → geometric correction → illumination correction → read answers
  (straightening first would bend the blur kernel)
- `"rl"` gave the best accuracy on real photos; `"wiener"` is the fastest
- Time per photo (sheet cropped, about 2400 × 1000 px): Wiener ≈ 1 s, R–L ≈ 6 s (CPU), Restormer ≈ 15 s (GPU)
