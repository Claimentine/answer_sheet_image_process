# Answer-sheet image processing: geometric correction + bubble / ID reader

Artifact 1 of the project (geometric distortion) and the shared reader.
The illumination module (Jingyi He) is in `illumination/` (see `illumination/README.md`); the combined pipeline calls it after this step.

## Install
    pip install -r requirements_geometry.txt
    python setup_uvdoc.py          # only for the learning-based method (clones UVDoc at a fixed commit)

## For the combined pipeline (teammates)
Order: deblur -> **geometric correction** -> illumination correction + binarization -> reader.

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

## Layout
| path | content |
|---|---|
| `geometry/geom.py` | v1 conventional: Otsu sheet mask, Hough angle, 4-edge line fit, homography, clipped-corner orientation |
| `geometry/robust.py` | v2: v1 + self-check + SIFT registration to `assets/blank_template.png` (works on any background / orientation) |
| `geometry/metrics.py`, `synthetic_eval.py` | alignment metrics (timing-mark dy, SIFT displacement), synthetic ground-truth test |
| `geometry/eval_dataset.py` | `python geometry/eval_dataset.py dev\|test` scores geometry methods by the reader |
| `geometry/run_geometry.py` | runs v1 on `dataset/gray_desk`, writes `geometry/results/rectified/` (needed by `omr/run_omr.py`) |
| `omr/omr.py` | template learned from blank sheets, bubble darkness / coverage, ID grid; `read_sheet` |
| `omr/run_omr.py` | reads the rectified gray-desk sheets, compares to the consensus |
| `ai/uvdoc_correct.py` | UVDoc wrapper (variants raw / crop / hybrid) |
| `ai/eval_ai.py` | `python ai/eval_ai.py dev\|test` all conventional and AI variants |
| `illumination/` | artifact 2, uneven illumination (Jingyi He): Otsu / Sauvola / red channel + background normalization / DE-GAN, 44 photos in `illumination/photos/`, see its README |
| `dataset/` | `manifest.csv` (46 photos of one filled card on 4 backgrounds, dev/test split by background, seed 253) and `make_split.py`. **The photos are not in the repo**: put the HEIC files in `dataset/gray_desk/`, `green_fabric/`, `wood_desk/`, `whiteboard/` (names and md5 are in the manifest) |
| `*/results/` | metric CSVs and figures (rectified images and overlays are regenerated) |

## Reproduce
(needs the photos in `dataset/<background>/`, see above)
    python geometry/run_geometry.py        # rectified gray-desk sheets
    python omr/run_omr.py
    python geometry/eval_dataset.py dev    # then `test` ONLY ONCE after all tuning (it was already used twice)
    python ai/eval_ai.py dev

## Results (`ai/eval_ai.py`, reader with per-block row refinement; "read exactly" = every selected bubble and the ID correct)
| method | dev (30) | test (16) |
|---|---|---|
| conventional, contour only | 19 | 6 |
| conventional + SIFT fallback | 27 | 11 |
| UVDoc alone | 3 | 0 |
| UVDoc after SIFT pre-alignment (hybrid, no re-registration) | 26 | 14 |

The 3-photo test difference is not significant (16 photos, same scene).

## Known limits
- Timing-mark detection uses a fixed brightness cutoff (G < 90): breaks on very dark photos. Needs a brightness-relative rule before it is combined with strong shadows.
- A single homography cannot remove paper bend; remaining failures are bent sheets on the whiteboard.
- Self-check can still accept a wrong result (silent misses: 9700 dev, 9712 test).
- Improper-mark variety in the data is tiny (2 questions).
