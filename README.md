# Robust optical mark recognition on answer sheets under real-world image degradations

ECE 253 final project, UC San Diego. Ruixin Fu, Jingyi He, Danni Ma.

Phone photos of a Scantron ParScore F-289 answer sheet are usually blurred, tilted or bent, and unevenly lit.
We build a pipeline that removes these three artifacts one after the other and reads the marked bubbles, and for
each artifact we compare a classical method with a learning-based one.

```
phone photo -> 1 deblur -> 2 geometric correction -> 3 illumination + binarization -> 4 reader -> answers
               Wiener/R-L   contour + homography      Otsu / Sauvola /                 grid from the
               vs Restormer + SIFT  vs  UVDoc         red channel + bg. norm.          red print,
                                                      vs DE-GAN                        ink ratio >= 0.45
```

| artifact | owner | classical method | learning-based method | folder |
|---|---|---|---|---|
| Motion blur | Danni Ma | Wiener, Richardson-Lucy with a kernel estimated from the cepstrum | Restormer (pretrained) | [`motion_blur/`](motion_blur/) |
| Geometric distortion | Ruixin Fu | Hough rotation, contour corners, homography, SIFT fallback | UVDoc (pretrained) | [`geometry/`](geometry/), [`ai/`](ai/), [`omr/`](omr/) |
| Uneven illumination | Jingyi He | Otsu, Sauvola, Sauvola on the red channel with background normalization | DE-GAN (pretrained and fine-tuned) | [`illumination/`](illumination/) |
| All three together | all | | | [`pipeline/`](pipeline/) |

## Repository layout

| path | content |
|---|---|
| `motion_blur/` | blur model, kernel estimation, deblurring, experiments on synthetic and real blur (own README) |
| `geometry/` | conventional correction (`geom.py`), self-check and SIFT registration (`robust.py`), metrics, evaluation scripts (own README) |
| `ai/` | UVDoc wrapper (`uvdoc_correct.py`) and the comparison of all geometry variants (`eval_ai.py`) |
| `omr/` | template-based bubble and ID reader used for the geometry experiments |
| `illumination/` | binarization methods, DE-GAN fine-tuning, experiments on 44 photos (own README) |
| `pipeline/` | combined-artifact experiment, one folder per step, with the images and result tables (own README) |
| `dataset/` | `manifest.csv` and `make_split.py` of the geometry photos (the photos themselves are not in the repository, see Data) |
| `requirements.txt`, `setup_uvdoc.py` | dependencies; script that clones UVDoc at the commit we used |

## Install

```
pip install -r requirements.txt
python setup_uvdoc.py        # only for UVDoc; clones third_party/UVDoc (MIT license)
```

Tested with Python 3.12. Restormer needs `torch` and `einops` and downloads its code and weights from the
official Restormer release on first use. The pretrained DE-GAN weights are not in the repository; the download link
is in `illumination/DE-GAN/README.md`. A GPU is not required: UVDoc takes 1-2 s per photo on a CPU, our
binarization 0.25 s per sheet, and Restormer minutes per photo.

## Reproduce the combined-artifact experiment

The 16 photos with two or three artifacts are in `motion_blur/data/combo/`. Each step reads the output of the
previous one, so the steps can be run one by one from the repository root. The images and tables of every step
are already in `pipeline/`.

```
cd motion_blur && python run_combo.py data/combo ../pipeline/1_deblur && cd ..   # 1 deblur (Restormer)
python pipeline/run_geometry_step.py        # 2 geometric correction, classical and UVDoc
python pipeline/run_illum_step.py           # 3 binarization: ours, Sauvola, Otsu
python pipeline/run_reader_step.py          # 4 read and score -> pipeline/4_reader/results.csv, summary.csv
python pipeline/make_combo_figures.py       # figures of the report
```

Steps 2 to 4 take about four minutes on a CPU. We reran them from the stored deblurred photos and obtained the
same numbers as in the tables below.

## Results

**Combined photos** (16 photos, 6 of them with all three artifacts; Restormer deblurring where needed). Question
accuracy counts all 100 questions; a reader that finds nothing would score 44 %.

| geometry | binarization | bubble acc. | question acc. | false marks / sheet | question acc., 6 photos with all three |
|---|---|---|---|---|---|
| classical | Otsu | 66.1 % | 42.7 % | 154.8 | 33.8 % |
| classical | Sauvola | 93.6 % | 75.3 % | 9.1 | 72.5 % |
| classical | ours | 94.8 % | 79.8 % | 3.1 | 77.2 % |
| UVDoc | Otsu | 67.3 % | 46.8 % | 152.4 | 37.5 % |
| UVDoc | Sauvola | 94.6 % | 78.2 % | 5.6 | 83.0 % |
| **UVDoc** | **ours** | **95.2 %** | **80.8 %** | **1.8** | **84.5 %** |

The binarization has the largest effect. UVDoc is clearly better on tilted sheets (97 % against 86 % question
accuracy) and somewhat better on slightly bent ones, but not on strongly bent ones (67 % against 78 %). Most of the
remaining errors are missed marks on bent sheets, where the reader's grid drifts away from the rows. Only 2 of the
16 sheets are read without any error.

**Single artifacts**

| artifact | main result |
|---|---|
| Geometric distortion (46 photos on 4 backgrounds; test set of 16) | photos read exactly: contour only 6, classical with SIFT fallback 11, UVDoc after SIFT alignment 14, UVDoc alone 0 |
| Uneven illumination (44 real photos, bubble accuracy) | Otsu 73.2 %, Sauvola 97.9 %, ours 99.2 %, DE-GAN pretrained 30.8 %, DE-GAN fine-tuned 99.0 % |
| Motion blur (question accuracy over 60 questions) | 45 px synthetic blur: none 28.0 %, Wiener and R-L about 98 %, Restormer 88.8 %. Real photos: none 66.5 %, Wiener 74.9 %, R-L 77.9 %, Restormer 72.0 % |

The geometry test set has only 16 photos of one sheet, so the three-photo difference between the classical method
and UVDoc is not statistically significant. Details, tables and figures are in the folders and in the report.

## Data

| set | location | photos in the repository |
|---|---|---|
| Geometry: 46 photos on 4 backgrounds, split into 30 development and 16 test photos | `dataset/manifest.csv` | **no** (about 100 MB of HEIC files); the manifest lists the file names and md5 sums |
| Illumination: 44 photos at 5 lighting levels; 10 blank photos used to fine-tune DE-GAN | `illumination/photos/`, `illumination/train_blank/` | yes |
| Motion blur: 10 sharp, 20 real blurred and 16 combined photos | `motion_blur/data/` | yes |

To rerun the geometry experiments (`geometry/run_geometry.py`, `geometry/eval_dataset.py`, `ai/eval_ai.py`), put
the HEIC files into `dataset/gray_desk/`, `green_fabric/`, `wood_desk/`, and `whiteboard/`. The geometry test
split has been used twice (once for the classical method, once for the comparison with UVDoc), so it should not
be used for further tuning.

## Known limits

- A single homography cannot remove paper bend, and UVDoc removes it only partly. Bent sheets are the main source
  of errors in the combined experiment.
- The geometry self-check can accept a wrong result (two such cases in the geometry sets).
- Timing-mark detection in `geometry/metrics.py` uses a fixed brightness cutoff and would fail on very dark photos.
- The geometry data show one sheet with improper marks in only two questions, and no light or erased marks.
- The combined set has 16 photos, deblurring was fixed to Restormer, and DE-GAN was not part of the combined
  comparison.

## Third-party code

[UVDoc](https://github.com/tanguymagne/UVDoc) (MIT) is cloned by `setup_uvdoc.py` and not modified;
[DE-GAN](https://github.com/dali92002/DE-GAN) is included in `illumination/DE-GAN/`; the Restormer code and weights
are downloaded by `motion_blur/deblur.py` from [swz30/Restormer](https://github.com/swz30/Restormer).
