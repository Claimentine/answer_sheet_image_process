# Illumination module (Jingyi He)

Artifact 2 (uneven illumination / shadows). Run the scripts from inside this folder (`cd illumination`).
In the combined pipeline: `sys.path.insert(0, "illumination"); import illum` and call `illum.illumination_correct(sheet)`.

## Install
    pip install -r requirements.txt          # tensorflow only needed for DE-GAN

## For the combined pipeline (teammates)
Order: deblur -> geometric correction -> **illumination correction + binarization** -> reader.

```python
import cv2, illum
sheet = ...                                   # COLOR image, already rectified (only the paper, upright)
binary = illum.illumination_correct(sheet)    # 1000 x 2590, ink = 0, paper = 255
# baselines: illum.illumination_correct(sheet, "sauvola") / (sheet, "otsu")
```
- Input must be **color** (the red channel removes the red printed form). Please do not convert to grayscale before this step.
- Any size is accepted; it is resized to 1000 x 2590, the size the parameters were tuned for.
- If you start from a raw photo without geometric correction, `illum.crop_sheet(cv2.imread(path))` finds the paper and rectifies it.
- To read the answers from the binary image: `reader.fill_ratios(binary, reader.locate(sheet))` gives a 100 x 5 ink ratio per bubble (filled if >= 0.45); `evaluate.score(...)` gives accuracy / FP / FN against a truth CSV.

## Scripts
| script | what it does |
|---|---|
| `compare.py photo.jpg [--synthetic]` | side-by-side figure of all methods + binary PNGs in `results/` |
| `evaluate.py photo.jpg truth.csv [--synthetic]` | accuracy / FP / FN of every method on one photo |
| `run_all.py photos truth.csv [--synthetic]` | every photo in `photos/<level>/`, writes `results/summary.csv` and `results/accuracy_vs_index.png` |
| `stress_test.py photo.jpg truth.csv` | stronger / hard-edged synthetic shadows + noise, ablation of the modification |

Photo folders for `run_all.py`: `photos/uniform`, `photos/dim`, `photos/lamp`, `photos/local`, `photos/half` (44 photos of one filled card, ground truth `truth_IMG_8328.csv`).
Everything (including DE-GAN fine-tuning on a GPU) also runs in `illumination_OMR.ipynb` on Google Colab (set `ROOT` in its first cell to where this folder is on your Drive).

## Methods
| function | role |
|---|---|
| `illum.otsu_binarize` | baseline: global Otsu on grayscale |
| `illum.sauvola_binarize` | learning-free method, unmodified Sauvola (window 51, k 0.2) |
| `illum.modified_binarize` | learning-free + our modification (below) |
| `degan.degan_binarize` | learning-based: DE-GAN, official code in `DE-GAN/`, pretrained binarization weights |
| `degan.degan_finetuned_binarize` | DE-GAN fine-tuned on our card (`finetune_degan.py`), threshold 0.95 chosen on synthetic validation |

Modification (`modified_binarize`, flags allow ablation):
1. `use_red`: red channel, so the red dropout ink (bubble outlines, letters, row shading) turns almost white.
2. `use_norm`: divide by a background map from morphological closing, kernel = 3 x bubble diameter (75 px). No smoothing of the map, so hard shadow edges stay sharp.
3. `ink_floor=0.75`: after normalization a pixel is ink only if darker than 0.75 x paper. (0.55 removed light marks.)

## DE-GAN weights
Download from the link in `DE-GAN/README.md`, unzip, and put
`binarization_generator_weights.h5` in `omr_illum/weights/`. It is then added to
all scripts automatically. About 40 s per sheet on CPU.

## Reader
`reader.py` is a simple reader used to score the binarization. `reader.locate(sheet)`
registers the red printed form of the sheet to a clean reference photo
(`layout_ref.npz`, ECC homography, checked against the timing marks), so a
slightly rotated, shifted or curved sheet still lines up; `reader.fill_ratios`
then measures the ink ratio inside each of the 500 bubbles (filled if >= 0.45).
The same reader is used for every method, so the comparison is fair.

Binary image convention: ink = 0 (black), paper = 255, size 1000 x 2590.

## DE-GAN fine-tuning
Run section 4 of `illumination_OMR.ipynb` on a Colab T4 GPU (1000 steps, about 10 min),
or `python finetune_degan.py train_blank 1000`.
Training uses only photos of the BLANK card (`train_blank/`): synthetic pencil
marks (random darkness, partial fills, texture) + random synthetic shadow
(strength 0.3-0.85) + noise as input; target = synthetic marks + timing marks,
red print = background. The filled test card is never seen. The output
threshold is chosen on synthetic validation sheets, not on the test photos.
Weights (`weights/degan_finetuned.weights.h5`) are not in the repo (too large).

## Results on real photos (results/summary.csv, 44 photos, accuracy over 500 bubbles per sheet)
| lighting | n | Otsu | Sauvola | +red | +red+norm (ours) | DE-GAN pretrained | DE-GAN fine-tuned |
|---|---|---|---|---|---|---|---|
| uniform | 9 | 95.2% | 97.5% | 99.1% | 99.1% | 36.2% | 99.1% |
| dim | 5 | 89.8% | 97.1% | 100.0% | 100.0% | 17.2% | 98.1% |
| lamp | 14 | 71.0% | 98.3% | 98.7% | 98.7% | 33.5% | 99.0% |
| local | 9 | 60.4% | 97.7% | 99.1% | 99.2% | 28.3% | 98.8% |
| half | 7 | 54.1% | 98.3% | 99.9% | 99.8% | 31.1% | 99.7% |

- Otsu fails under shadows (up to ~226 blank bubbles read as filled per sheet).
- Ours: 0 false positives in every shadowed condition; remaining errors are missed light marks under desk-lamp glare.
- Ablation on synthetic hard-edged shadows (`results/stress_test.csv`): only red + norm stays at 0 errors in all 9 conditions; DE-GAN fine-tuned drops to ~78-85% under 90% shadows (outside its training range).
