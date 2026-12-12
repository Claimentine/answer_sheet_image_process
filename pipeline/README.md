# Combined-artifact pipeline

16 real photos that contain two or three artifacts at once (tilted, bent or slightly bent sheet, shadow, motion
blur) go through all stages. The input photos are in `../motion_blur/data/combo/`; the file name tells the
artifacts, for example `bend_shadow_blur_01`. Ground truth: the answer key of the marked sheet
(`../motion_blur/metrics.py`, questions 1-60, 66 marks).

| step | script (run from the repository root) | output | by |
|---|---|---|---|
| 1 deblur | `cd motion_blur && python run_combo.py data/combo ../pipeline/1_deblur` | `1_deblur/*.jpg`, `deblur_log.csv` | Danni Ma |
| 2 geometry | `python pipeline/run_geometry_step.py` | `2_geometry/{conventional,ai}/*.jpg`, `geometry_log.csv` | Ruixin Fu |
| 3 illumination | `python pipeline/run_illum_step.py` | `3_illum/{conventional,ai}/<name>__{ours,sauvola,otsu}.png`, `illum_log.csv` | Jingyi He |
| 4 reader | `python pipeline/run_reader_step.py [conventional ai]` | `4_reader/results.csv`, `summary.csv` | Jingyi He |
| figures | `python pipeline/make_combo_figures.py` | `4_reader/figures/*.png` | Jingyi He |

Each step keeps the file names, so the next step reads the previous folder directly.

- **Stage interfaces.** Step 1 outputs an upright colour photo, step 2 a colour sheet of 1200 x 3106 px, step 3 a
  binary sheet of 1000 x 2590 px (ink = 0). Colour is kept until step 3, which uses the red channel.
- **Order.** Deblurring comes before geometric correction, because a perspective warp would turn a straight blur
  kernel into one that changes across the sheet.
- **Geometry.** Both geometry methods are run (classical with SIFT fallback, and SIFT alignment + UVDoc). The
  self-check result of every output is in `2_geometry/geometry_log.csv`; outputs that fail it are kept and read.
- **Reader.** The bubble grid is located once per photo on the colour sheet (`illumination/reader.py`), and the
  three binarizations are read at the same positions, so only the binarization differs.
- **Not included.** DE-GAN is not part of this comparison, and deblurring is fixed to Restormer.

Summary of `4_reader/summary.csv`: UVDoc + our binarization is best (95.2 % bubble accuracy, 80.8 % question
accuracy over 100 questions); see the top-level README for the full table.
