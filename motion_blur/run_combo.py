# Step 1 of the combined pipeline: deblur the combined-artifact photos.
# Usage: python run_combo.py <input folder> <output folder>
# Photos with "blur" in the name are deblurred; the others are only prepared.
# File names stay the same, so the next step can use the output folder directly.
#
# Restormer is used here: it needs no blur kernel. On these photos (bent or tilted
# sheets, shadows, uneven hand motion) the kernel estimate was often wrong,
# so Wiener and R-L made the blurred photos worse.
import os
import sys
import glob
import cv2

from prepare_photos import upright, crop
from deblur import deblur_photo

IN_DIR = sys.argv[1] if len(sys.argv) > 1 else "../dataset/combo"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "../pipeline/1_deblur"
METHOD = "restormer"   # "wiener", "rl" or "restormer"
HEIGHT = 2576          # resize so all photos have the same scale

os.makedirs(OUT_DIR, exist_ok=True)
log = ["photo,deblurred,method"]

for path in sorted(glob.glob(os.path.join(IN_DIR, "*.jpg"))):
    name = os.path.basename(path)
    img = upright(cv2.imread(path))
    img = cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT),
                     interpolation=cv2.INTER_AREA)
    img = crop(img)

    if "blur" in name:
        img = deblur_photo(img, method=METHOD)
        log.append(f"{name},True,{METHOD}")
    else:
        log.append(f"{name},False,")

    cv2.imwrite(os.path.join(OUT_DIR, name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(name, "done")

open(os.path.join(OUT_DIR, "deblur_log.csv"), "w").write("\n".join(log) + "\n")
