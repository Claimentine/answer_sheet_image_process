"""Run all binarization methods on one or more photos and save a comparison
figure per photo.   Usage:  python compare.py photo1.jpg [photo2.jpg ...]
Add --synthetic to also make shadowed versions of each photo."""
import sys, os, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import illum

OUT = "results"
os.makedirs(OUT, exist_ok=True)

METHODS = {
    "Otsu (baseline)":           illum.otsu_binarize,
    "Sauvola":                   illum.sauvola_binarize,
    "Sauvola + red channel":     lambda im: illum.modified_binarize(im, use_norm=False),
    "Sauvola + red + bg norm\n(ours)": illum.modified_binarize,
}
try:                                  # DE-GAN only if the weights are there
    import degan
    if os.path.exists(degan.WEIGHTS):
        METHODS["DE-GAN (pretrained)"] = degan.degan_binarize
    if os.path.exists(degan.FINETUNED):
        METHODS["DE-GAN (fine-tuned)"] = degan.degan_finetuned_binarize
except ImportError:
    pass


def run(name, sheet):
    idx = illum.nonuniformity_index(sheet)
    outs = {m: f(sheet) for m, f in METHODS.items()}
    for m, b in outs.items():                         # binary PNGs for Ruixin
        tag = m.split("\n")[0].replace(" ", "_").replace("(", "").replace(")", "").replace("+", "").replace("__", "_")
        cv2.imwrite(f"{OUT}/{name}__{tag}.png", b)
    # figure: full sheet + zoom on the top answer rows
    n = len(outs) + 1
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 11),
                           gridspec_kw={"height_ratios": [3, 1.2]})
    zoom = (slice(950, 1350), slice(0, 1000))
    panels = [("Input  (non-uniformity %.2f)" % idx, cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))]
    panels += list(outs.items())
    for j, (t, im) in enumerate(panels):
        cmap = None if im.ndim == 3 else "gray"
        ax[0, j].imshow(im, cmap=cmap); ax[0, j].set_title(t, fontsize=10)
        ax[1, j].imshow(im[zoom], cmap=cmap)
        for a in ax[:, j]: a.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}__compare.png", dpi=110)
    plt.close()
    print(f"{name}: non-uniformity index = {idx:.2f}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    synth = "--synthetic" in sys.argv
    for p in args:
        name = os.path.splitext(os.path.basename(p))[0]
        sheet = illum.crop_sheet(cv2.imread(p))
        cv2.imwrite(f"{OUT}/{name}__sheet.jpg", sheet)
        run(name, sheet)
        if synth:
            run(name + "_synGradient", illum.add_gradient(sheet, 0.6))
            run(name + "_synLocal", illum.add_local_shadow(sheet, 0.55, (0.35, 0.45), 0.35))
            run(name + "_synHalf", illum.add_shadow(sheet, 0.65, 0.5))
