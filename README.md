# Robust answer-sheet reading (ECE 253 group project)

Reading the bubbles and student ID on phone photos of a filled answer sheet that suffer from
three artifacts, each handled by one module, plus the combined pipeline that chains them:

| artifact | module | owner | details |
|---|---|---|---|
| motion blur | `motion_blur/` | Danni Ma | `motion_blur/README.md` |
| geometric distortion (perspective, rotation, bend) + bubble / ID reader | `geometry/`, `omr/`, `ai/` | this README | below |
| uneven illumination / shadows | `illumination/` | Jingyi He | `illumination/README.md` |
| all three combined | `pipeline/` | team | below |

Pipeline order: **deblur -> geometric correction -> illumination correction + binarization -> reader**.
Deblurring goes first because straightening the sheet would bend the blur kernel; illumination
goes after geometry because it expects an upright, paper-only colour sheet.

## Install
    pip install -r requirements_geometry.txt
    python setup_uvdoc.py                         # only for the learning-based geometry (clones UVDoc at a fixed commit)
    pip install -r illumination/requirements.txt  # tensorflow only needed for DE-GAN
    pip install scikit-image pandas tqdm einops   # motion blur; Restormer weights download on first use

## Combined pipeline (`pipeline/`)
Run from the repository root. Each step reads the previous step's folder and keeps the file names.

    cd motion_blur && python run_combo.py ../dataset/combo ../pipeline/1_deblur && cd ..   # step 1
    python pipeline/run_geometry_step.py                                                   # step 2
    python pipeline/run_illum_step.py                                                      # step 3
    python pipeline/run_reader_step.py                                                     # step 4
    python pipeline/make_combo_figures.py                                                  # figures

| step | script | method(s) | output |
|---|---|---|---|
| 1 deblur | `motion_blur/run_combo.py` | upright + crop; photos with `blur` in the name deblurred with **Restormer** (no kernel needed; on these bent / shadowed photos the cepstrum kernel estimate was often wrong, so Wiener and R-L made them worse) | `pipeline/1_deblur/*.jpg`, `deblur_log.csv` |
| 2 geometry | `pipeline/run_geometry_step.py` | both branches: `conventional` (contour + self-check + SIFT fallback) and `ai` (SIFT pre-alignment + UVDoc) | `pipeline/2_geometry/<branch>/*.jpg` (colour 1200 x 3106), `geometry_log.csv` (self-check, timing marks, layout NCC, time) |
| 3 illumination | `pipeline/run_illum_step.py` | `ours` (red channel + background normalization + Sauvola), `sauvola`, `otsu` | `pipeline/3_illum/<branch>/<name>__<method>.png` (binary 1000 x 2590, ink = 0), `illum_log.csv` (non-uniformity index, time) |
| 4 reader | `pipeline/run_reader_step.py` | `illumination/reader.py`: bubble grid located **once per photo** from the colour sheet, so all illumination methods are read at the same positions; filled if >= 45 % ink | `pipeline/4_reader/results.csv`, `summary.csv`, `figures/` |

Data: 16 photos of one card (questions 1-60 filled, 61-100 blank; key in `motion_blur/metrics.py`),
named `<shape>_<artifacts>_NN.jpg` with shape `tilt` / `bendmild` / `bend` and artifacts `shadow`, `blur` or both, 2 photos per condition.
The raw photos (`dataset/combo/`) are not in the repo, but the step-1 outputs are, so steps 2-4 can be rerun directly.

### Results (mean over 16 photos, 500 bubbles per sheet)
| geometry | illumination | bubble acc. | question acc. | FP / sheet | FN / sheet |
|---|---|---|---|---|---|
| conventional | Otsu | 66.1 % | 42.8 % | 154.8 | 14.6 |
| conventional | Sauvola | 93.6 % | 75.3 % | 9.1 | 22.8 |
| conventional | **ours** | 94.8 % | 79.8 % | 3.1 | 23.1 |
| AI (UVDoc) | Otsu | 67.3 % | 46.8 % | 152.4 | 10.9 |
| AI (UVDoc) | Sauvola | 94.6 % | 78.2 % | 5.6 | 21.6 |
| AI (UVDoc) | **ours** | **95.2 %** | **80.8 %** | 1.8 | 22.4 |

- Otsu fails under shadows (about 150 false positives per sheet); the illumination step removes almost all of them.
- Tilted sheets are read almost perfectly (AI + ours: 99-100 % bubbles); the remaining errors are on bent sheets and are mostly **false negatives** from a misplaced bubble grid, not from the binarization (`figures/fig_combo_failure.png`).
- Geometry self-check passed on 10/16 (AI) and 8/16 (conventional) photos; when it passed, AI + ours reached 97.9 % bubble / 90.8 % question accuracy, against 90.7 % / 64.2 % when it failed.
- Per-condition numbers are in `pipeline/4_reader/summary.csv`. With 2 photos per condition, differences of a few percent are not meaningful.

## Geometric correction + reader (this module)

### Use in code
```python
import sys; sys.path[:0] = ["geometry", "omr", "ai"]
import geom, robust, omr, uvdoc_correct

bgr, _ = geom.load_image("photo.HEIC")            # or cv2.imread(...) for a jpg

# conventional (contour -> self-check -> SIFT registration to the blank template)
r = robust.correct_geometry_v2(bgr)               # r.full: COLOR 1200 x 3106, upright, paper only
                                                  # r.ok: self-check passed (55-61 timing marks, layout NCC >= 0.35)
# learning-based (pretrained UVDoc after a SIFT pre-alignment), ~2 s / photo on CPU
r = uvdoc_correct.correct_ai(bgr, variant="hybrid", register=False)

sheet = r.full
# sys.path.insert(0, "illumination"); import illum
# binary = illum.illumination_correct(sheet)   # color in, 1000 x 2590 binary out (ink = 0)
# or read it directly:
tpl  = omr.build_template([...rectified blank sheets...])   # see omr/run_omr.py
read = omr.read_sheet(sheet, tpl, refine_rows=True)          # read.selected, read.improper, read.id_string
```
Output sheet: 1200 x 3106 px (4.25 in x 11 in, aspect 2.588), colour BGR, upright.
Illumination's `illumination_correct` resizes to 1000 x 2590, so it accepts this directly.

### Reproduce
(needs the photos in `dataset/<background>/`, see Layout)

    python geometry/run_geometry.py        # rectified gray-desk sheets
    python omr/run_omr.py
    python geometry/eval_dataset.py dev    # then `test` ONLY ONCE after all tuning (it was already used twice)
    python ai/eval_ai.py dev

### Results (`ai/eval_ai.py`, reader with per-block row refinement; "read exactly" = every selected bubble and the ID correct)
| method | dev (30) | test (16) |
|---|---|---|
| conventional, contour only | 19 | 6 |
| conventional + SIFT fallback | 27 | 11 |
| UVDoc alone | 3 | 0 |
| UVDoc after SIFT pre-alignment (hybrid, no re-registration) | 26 | 14 |

The 3-photo test difference is not significant (16 photos, same scene).

## Layout
| path | content |
|---|---|
| `motion_blur/` | motion blur (Danni Ma): Wiener / Richardson-Lucy with cepstrum kernel estimation, Restormer; synthetic and real-photo experiments; `run_combo.py` is pipeline step 1. See its README |
| `geometry/geom.py` | v1 conventional: Otsu sheet mask, Hough angle, 4-edge line fit, homography, clipped-corner orientation |
| `geometry/robust.py` | v2: v1 + self-check + SIFT registration to `assets/blank_template.png` (works on any background / orientation) |
| `geometry/metrics.py`, `synthetic_eval.py` | alignment metrics (timing-mark dy, SIFT displacement), synthetic ground-truth test |
| `geometry/eval_dataset.py` | `python geometry/eval_dataset.py dev\|test` scores geometry methods by the reader |
| `geometry/run_geometry.py` | runs v1 on `dataset/gray_desk`, writes `geometry/results/rectified/` (needed by `omr/run_omr.py`) |
| `omr/omr.py` | template learned from blank sheets, bubble darkness / coverage, ID grid; `read_sheet` |
| `omr/run_omr.py` | reads the rectified gray-desk sheets, compares to the consensus |
| `ai/uvdoc_correct.py` | UVDoc wrapper (variants raw / crop / hybrid) |
| `ai/eval_ai.py` | `python ai/eval_ai.py dev\|test` all conventional and AI variants |
| `illumination/` | uneven illumination (Jingyi He): Otsu / Sauvola / red channel + background normalization / DE-GAN, plus `reader.py` used by pipeline step 4. See its README |
| `pipeline/` | combined pipeline: step scripts, intermediate images of every step, `4_reader/` results and figures |
| `dataset/` | `manifest.csv` (46 photos of one filled card on 4 backgrounds, dev/test split by background, seed 253) and `make_split.py`. **The photos are not in the repo**: put the HEIC files in `dataset/gray_desk/`, `green_fabric/`, `wood_desk/`, `whiteboard/` (names and md5 are in the manifest), and the combined-artifact photos in `dataset/combo/` |
| `*/results/` | metric CSVs and figures (rectified images and overlays are regenerated) |

## Known limits
- A single homography cannot remove paper bend; bent sheets are the main remaining failure, both in the geometry experiment (whiteboard) and in the combined pipeline (false negatives from a misplaced bubble grid).
- Timing-mark detection uses a fixed brightness cutoff (G < 90): breaks on very dark photos.
- Self-check can still accept a wrong result (silent misses: 9700 dev, 9712 test).
- Blur-kernel estimation is unreliable on bent / shadowed sheets, so the pipeline uses the kernel-free Restormer (slow on CPU).
- Small data: one card, improper-mark variety is tiny (2 questions), 2 photos per combined condition.
