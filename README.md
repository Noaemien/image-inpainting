# Fill the Gaps: hackathon starter kit

Starter kit for **problem 1.3: Probabilistic Inpainting and Scan Prediction** (the full challenge is in [`PROBLEM.md`](PROBLEM.md)).

With this kit you can take clean microscopy images and damage them on purpose. It can punch holes, drop scan lines and sprinkle dust over them. For every image you get three things:

1. the **damaged image**, which your method takes as input,
2. the **mask**, which marks exactly which pixels were damaged,
3. the **clean original**, which is the target your method tries to recover.

Then you score your reconstructions with the same script as every other team.

![All damage types on one image](gallery_camera.png)

---

## What's in the kit

```
starter_kit/
├── PROBLEM.md              the challenge
├── README.md               this guide
├── scar.py                 damage your images (12 damage types, lossless saving)
├── evaluate.py             score reconstructions (MSE, PSNR, SSIM, Pearson and more)
├── scar_notebook.ipynb     the whole workflow step by step, with plots
├── images/                 example master images; put your own images here
├── gallery_camera.png      every damage type on one image
├── check_setup.py          checks that everything works on your computer
├── environment.yml         conda environment
├── requirements.txt        pip packages (core)
├── requirements-ml.txt     optional: PyTorch for deep-learning methods
├── setup_env.bat           one-click setup for Windows
├── setup_env.sh            one-click setup for macOS / Linux
└── .gitignore              keeps generated images and environments out of git
```

---

## 1. Setup (5 minutes)

You need **Python 3.9 or newer**. Use any of the four options below.

### Option A: one-click setup
- **Windows:** double-click `setup_env.bat`
- **macOS / Linux:** in a terminal in this folder, run `bash setup_env.sh`

The script uses conda if you have it, otherwise it creates a local environment in `.venv`. It installs everything, registers the Jupyter kernel **"Python (hackathon)"** and runs the check. At the end it prints the command to activate the environment.

### Option B: conda
```bash
conda env create -f environment.yml
conda activate hackathon
python -m ipykernel install --user --name hackathon --display-name "Python (hackathon)"
python check_setup.py
```

### Option C: pip + virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate          # macOS / Linux
pip install -r requirements.txt
python check_setup.py
```

### Option D: Google Colab (no installation, free GPU)
1. Upload the `starter_kit` folder to your Google Drive ("My Drive").
2. In Drive, right-click `scar_notebook.ipynb` → **Open with → Google Colaboratory**.
3. For a GPU: **Runtime → Change runtime type → T4 GPU → Save**. Do this before running anything.
4. Run this as the first cell:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   %cd /content/drive/MyDrive/starter_kit
   !pip install -q "scikit-image>=0.21" "tifffile>=2023.7"
   !nvidia-smi        # shows the GPU (e.g. Tesla T4) if step 3 worked
   ```

On Colab:
- **Don't install `requirements.txt` or `requirements-ml.txt`.** Colab already has PyTorch with GPU support, numpy, pandas, matplotlib and its own Jupyter. Reinstalling them can replace the GPU build or break the session.
- **Use the GPU in your code** with `device = "cuda" if torch.cuda.is_available() else "cpu"`.
- **Colab forgets everything when the session ends.** Save scarred images, reconstructions and model checkpoints inside the `starter_kit` folder on Drive.
- **Reading many images from Drive is slow.** For training, copy the data first with `!cp -r /content/drive/MyDrive/starter_kit /content/`, then copy the results back to Drive at the end.
- **The free tier has limits:** a GPU isn't always available, sessions disconnect when idle or after some hours, and GPU time is limited. Save checkpoints regularly.

### Deep learning (optional)
For PyTorch, run `pip install -r requirements-ml.txt` inside the environment. **With an NVIDIA GPU,** first install torch using the command for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/). `check_setup.py` tells you whether a GPU is found.

### Check that it works
```bash
python check_setup.py
```
It checks every package and runs a small end-to-end test: scar → save → reload → score. When everything works, it ends with **"All good."**

### Start working
- **Notebook:** run `jupyter lab`, open `scar_notebook.ipynb` and pick the kernel **"Python (hackathon)"**. It walks through the whole workflow with plots: read your image folder → load and look at the data → choose the scars → process every image → save without losing quality → reload and check → score. Set `IMAGE_DIR` in the first cell and run all cells.
- **Command line:** `python scar.py --list` prints every damage type, its settings and the ready-made recipes.

---

## 2. Your first scars (5 minutes, command line)

Put your images in a folder, e.g. `images/`. Supported formats are PNG, JPG, TIF/TIFF (8-bit, 16-bit or float) and NPY. Then pick what you want to do:

**See every damage type on one of your images**
```bash
python scar.py images/my_image.tif --gallery my_gallery.png
```

**Damage every image with one recipe**
```bash
python scar.py images/ out/ --recipe afm_scan --preview
```

**Combine several damage types into one scar**
```bash
python scar.py images/ out/ -m lakes -m blobs -m random_rows --preview
```

**One output per damage type (to compare them)**
```bash
python scar.py images/ out/ --mode each -m lakes -m blobs -m lines -m random_rows --preview
```

`--preview` saves a PNG per output showing *original | damaged | mask* side by side. Open a few before you train anything.

---

## 3. Damage types

| Name | What it looks like | Typical real-world cause |
|---|---|---|
| `cut` | everything past a straight line is gone | scan aborted, tip crash, drift out of frame |
| `lakes` | a few big holes with torn edges | contamination, sample damage, beam damage |
| `blobs` | many small round spots | dust, dead pixels |
| `lines` | random straight lines (horizontal, vertical, diagonal or mixed) | scratches, glitches |
| `random_rows` | random full scan lines missing | lost lines in scanning probe microscopy |
| `random_cols` | random full columns missing | detector column defects |
| `pixel_runs` | short runs of missing pixels along a scan line: e.g. 10 px gone, normal pixels, 12 px gone further along… | partial line dropouts, tip skipping, short signal losses |
| `regular_rows` / `regular_cols` | every n-th line missing | periodic artefacts, undersampling |
| `fibonacci` | groups of lines at spacing 0, 1, 2, 3, 5, 8, 13… | structured sparse sampling |
| `geometric` | groups of lines at spacing 1, 2, 4, 8… | structured sparse sampling |
| `from_file` | your own mask, the same on every image | a fixed sampling pattern from your instrument |

### Changing the settings

Settings go after the name: `name:key=value;key=value`.

```bash
-m "random_rows:fraction=0.2"                       # 20 % of rows missing
-m "pixel_runs:length_range=(10,12);gap_range=(30,60)"   # 10-12 px missing, then 30-60 px normal, repeat
-m "pixel_runs:fraction_lines=1.0;direction='vertical'"  # runs on every column instead of rows
-m "lines:orientation=mixed;n_lines=40;thickness=2"
-m "lakes:n_lakes=3;roughness=0.4"
-m "cut:side='left';frac=0.3"
-m "regular_rows:interval=4;keep_every=True"        # keep only every 4th row (75 % missing)
-m "from_file:path='my_mask.npy';invert=True"       # invert=True if your mask file uses 1 = keep
```

Sizes scale with the image, so a 256 px image and a 2048 px image lose a similar fraction. To give sizes in absolute pixels, add `relative=False`.

### Ready-made recipes

| Recipe | Contents |
|---|---|
| `afm_scan` | random missing rows + a few thick horizontal lines |
| `undersampled_2x` | every 2nd row missing (50 %) |
| `undersampled_4x` | only every 4th row kept (75 % missing) |
| `aborted_scan` | bottom quarter cut off + a few missing rows |
| `detector_dust` | small blobs |
| `torn` | large holes with torn edges |
| `stem_mixed` | holes + blobs + mixed lines |
| `everything` | cut + lines + holes + blobs (hard!) |
| `structured_lines` | Fibonacci rows + geometric columns |
| `pixel_dropouts` | short missing pixel runs (8–14 px) on half of the scan lines |

### Writing your own recipe

Save this as `my_recipes.json`:
```json
{
  "light":  [["random_rows", {"fraction": 0.05}], ["blobs", {"n_blobs": 50}]],
  "brutal": [["lakes", {"n_lakes": 8}], ["random_rows", {"fraction": 0.4}]]
}
```
Then use it:
```bash
python scar.py images/ out/ --recipe-file my_recipes.json --recipe light --recipe brutal --mode each
```

---

## 4. Building a training set

For training you want many different damage patterns. Random mode picks 1–3 damage types per image with randomised settings:

```bash
python scar.py images/ train_scarred/ --mode random --variants 10 \
       --min-coverage 0.05 --max-coverage 0.5
```

* `--variants 10` makes 10 different damaged versions of every image.
* `--min-coverage` / `--max-coverage` keep the damaged fraction of pixels between 5 % and 50 %.
* `--k 2` (or `--k 1-3`) sets how many damage types are combined.
* `--pool random_rows,pixel_runs,lines,regular_rows` draws only from the types you list. This one is useful if your challenge is scan-line repair only.
* `--resize 256` resizes everything first, so all images in a batch have the same shape. Resizing changes your pixels, so only use it if your model needs one fixed size.

**Use different seeds for train and test** so the test set never contains the exact training masks:
```bash
python scar.py train_imgs/ train_out/ --mode random --variants 10 --seed 1
python scar.py test_imgs/  test_out/  --mode random --variants 3  --seed 2
```
The same command with the same seed always gives exactly the same output, so a teammate can regenerate your data with the same command.

---

## 5. What to fill the holes with

Scars are **black by default**. `--fill` changes what value the damaged pixels get:

| Fill | Use it when |
|---|---|
| `black` (default) | the standard choice: 0 for 8/16-bit images, the lowest value for float images (e.g. AFM heights) |
| `white` | your background is dark, so black scars disappear into it. White uses the brightest value in the image. |
| `zero` | you want exactly 0. On float height data this can be mid-grey, not black. |
| `mean` | you don't want a strong edge around the holes |
| `noise` | you want holes that look like random texture instead of a flat value |
| `nan` | your code handles missing values explicitly (output is saved as a float TIFF/NPY that holds every original value exactly) |
| `value --fill-value 123` | you want a specific value |

Whichever fill you pick, **always pass the mask to your method as well**. The fill value alone does not tell your method which pixels are missing.

---

## 6. Saving without losing quality

Every scarred image is saved so that **nothing except the scars changes**:

* **Same size and same bit depth** as your original (8-bit stays 8-bit, 16-bit stays 16-bit, float stays float).
* **Lossless file types only.** TIFF, PNG and NPY are used, and JPG is never written. If a file type can't hold your data exactly (e.g. float data or 16-bit colour in PNG), TIFF is used automatically.
* **Pixel size is kept:** TIFF resolution tags are copied from the original.
* **Alpha channels are untouched** in RGBA images.
* **Every file is read back after saving** and compared with the data in memory. If anything differs, the script stops with an error.

So every pixel outside the mask is bit-identical to your clean image. Step 6 of the notebook shows this check on your own data.

## 7. What you get

```
out/
  image__lakes+blobs.tif                damaged image (same bit depth as the input)
  masks/image__lakes+blobs_mask.png     white (255) = damaged, black (0) = kept
  previews/image__lakes+blobs.png       original | damaged | mask   (with --preview)
  manifest.csv                          one row per output
```

`manifest.csv` lists, for every output, the clean source image, the damaged image, the mask, the damage types and settings, the seed and the **coverage** (fraction of damaged pixels). Use it to pair inputs with targets and to report results per damage type or per damage level.

More options:
* `--keep-convention` writes masks as white = kept, if your model expects that.
* `--save-mask-npy` also saves the mask as a boolean `.npy`.
* `--compressed` also saves the image with fully missing rows removed. This is what an undersampled scan actually records, and it's useful if you want to reconstruct from the short image.
* `--recursive` also finds images in subfolders.

---

## 8. Using it from Python

```python
import numpy as np
from scar import make_mask, apply_scar, scar_array, RECIPES, read_image

img = read_image("images/my_image.tif")

# a recipe
damaged, mask = scar_array(img, RECIPES["afm_scan"], seed=0)

# your own combination
mask = make_mask(img.shape[:2], [("lakes", {"n_lakes": 4}),
                                 ("random_rows", {"fraction": 0.2})], seed=1)
damaged = apply_scar(img, mask, fill="nan")

# save losslessly (checks the file after writing; returns the path actually used)
from scar import write_image, read_tiff_meta
write_image("out/my_image__scarred.tif", damaged, tiff_meta=read_tiff_meta("images/my_image.tif"))
write_image("out/masks/my_image__scarred_mask.png", mask.astype("uint8") * 255)
```

Generating fresh damage on the fly inside a training loop gives effectively unlimited variety:

```python
from scar import make_mask, apply_scar, random_specs
rng = np.random.default_rng(0)

def batch(clean_images):
    inputs, masks = [], []
    for im in clean_images:
        specs = random_specs(rng, k=(1, 3))          # random damage types + settings
        m = make_mask(im.shape[:2], specs, seed=int(rng.integers(2**32)))
        inputs.append(apply_scar(im, m, fill="zero"))
        masks.append(~m)                             # many networks want 1 = valid pixel
    return np.stack(inputs), np.stack(masks), np.stack(clean_images)
```

The mask is `True` where pixels are damaged.

---

## 9. Scoring your restoration with `evaluate.py`

`evaluate.py` loads each reconstructed image together with its ground truth (the clean image) and its mask, and computes the metrics **on the missing pixels only**. Every team uses the same script, so results can be compared.

**Save your reconstructions** in one folder, one file per scarred image, with **the same name** as the scarred image (`.tif`, `.png` or `.npy`). Then run:

```bash
python evaluate.py --manifest scarred/manifest.csv --recon my_reconstructions/
```

The ground truth and masks are found through `manifest.csv`. You get a summary on screen and a per-image table in `my_reconstructions/evaluation.csv`.

Other ways to call it:
```bash
# one image
python evaluate.py --gt images/19.tif --recon recon/19__lakes.tif --mask scarred/masks/19__lakes_mask.png

# two folders with identical file names (+ mask folder with <name>_mask.png)
python evaluate.py --gt clean/ --recon recon/ --mask masks/

# with a per-pixel uncertainty map (e.g. std), same file names as the reconstructions
python evaluate.py --manifest scarred/manifest.csv --recon recon/ --uncertainty recon_std/
```

### The metrics

| Group | Metric | Better | What it tells you |
|---|---|---|---|
| Accuracy | **MSE**, **MAE**, **NRMSE** (RMSE / data range), **max error** | lower | how far each pixel is from the truth |
| | **PSNR** (dB) | higher | the same, on a log scale |
| Structure | **SSIM** | higher (max 1) | local contrast and structure match |
| | **Pearson correlation** | higher (max 1) | the fill follows the real pattern |
| Sharpness | **gradient correlation** | higher (max 1) | edges are kept, not blurred away |
| Realism | **distribution distance** | lower | the filled values (heights, intensities) are distributed like real data |
| | **spectrum error** (whole image) | lower | same texture or lattice frequencies as the real image |
| Uncertainty | **uncertainty vs error** | higher (max 1) | your method is unsure exactly where it is wrong |
| | **coverage 90 %** | close to 0.90 | the truth is within ±1.645 × std in 90 % of the missing pixels. Below 0.90 means overconfident, above means too cautious. |

MSE, PSNR, SSIM and Pearson are also given for the whole image, **for reference only**. They always look better, because most pixels were measured and never changed.

A blurry fill can score a decent PSNR but will lose on gradient correlation and spectrum error. That's why several metrics are reported.

The same metrics are available in Python:
```python
from evaluate import compute_metrics
scores = compute_metrics(ground_truth, reconstruction, mask)               # mask: True = missing
scores = compute_metrics(ground_truth, reconstruction, mask, uncertainty)  # + uncertainty metrics
```

Use `manifest.csv` to split your scores by damage type and amount of damage (`coverage`). This shows how the skipping pattern affects your method.

---

## 10. Troubleshooting

* **I can't see the damage.** Your background is probably dark, so black scars blend in. Use `--fill white`.
* **Everything is destroyed.** Use `--max-coverage 0.4`, fewer damage types (`--k 1`), or lower settings (e.g. `n_lakes=3`).
* **The output is a .tif but my input was a .png.** The data no longer fits PNG exactly (e.g. NaN fill needs floats), so TIFF is used to avoid losing quality. JPG inputs are saved as PNG, because JPG compression would blur the scars and change the other pixels.
* **My mask file is the wrong way round.** Use `invert=True` in `from_file`.
* **Images have different sizes.** That's fine, each mask is made to fit each image. Add `--resize 256` if your model needs one size.
* **I want my teammate to get the same data.** Share the command and the `--seed`.
* **`ModuleNotFoundError` in the notebook.** The notebook is using the wrong kernel. Pick **"Python (hackathon)"** (Kernel → Change kernel).
* **Windows: "python is not recognized" or the Microsoft Store opens.** Install Python from python.org and tick "Add python.exe to PATH", or install Miniforge. Then run `setup_env.bat` again.
* **conda is very slow.** Use Miniforge (it includes the fast mamba solver), or use Option C.
* **`evaluate.py` says "no reconstruction found".** Your reconstruction must have the same name as the scarred image (only the extension may differ).
* **`evaluate.py` says "contains NaN".** Every missing pixel must be filled in your reconstruction.
