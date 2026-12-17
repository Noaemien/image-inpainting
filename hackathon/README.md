# Hackathon work

Our models for challenge 1.2 / 1.3 "Fill the Gaps" ([`PROBLEM.md`](../PROBLEM.md)).
Everything made during the hackathon lives in this folder, apart from the starter kit
(`scar.py`, `evaluate.py`, `data/`, `scripts/prepare_splits.py` at the repository root).

| Model | Doc | Test PSNR | SSIM | gradient corr. | uncertainty vs error | coverage 90 % |
|---|---|---|---|---|---|---|
| Probabilistic U-Net, 7.85 M | [UNET-7.85m.md](UNET-7.85m.md) | 35.06 dB | 0.868 | 0.642 | 0.419 | 0.923 |
| Conditional diffusion, 14.6 M | [DIFFUSION-14.6m.md](DIFFUSION-14.6m.md) | 39.81 dB | 0.940 | 0.734 | **0.607** | 0.852 |
| Conditional diffusion, 14.6 M + augmentation | [DIFFUSION-14.6m.md](DIFFUSION-14.6m.md#run-2-with-data-augmentation-best-so-far) | 40.37 dB | 0.949 | 0.744 | **0.582** | 0.893 |
| Biharmonic inpainting (no learning) | [BASELINES.md](BASELINES.md) | 40.14 dB | 0.952 | 0.741 | – | – |
| **Hybrid: diffusion + biharmonic** | [BASELINES.md](BASELINES.md#hybrid-diffusion--biharmonic-best-so-far) | **41.00 dB** | **0.962** | **0.758** | 0.564 | **0.908** |

Scores from `evaluate.py` on the 736 test images, missing pixels only. The second diffusion run also
changed the code (stabilised training), the length (200 epochs) and the sampling (16 draws, median),
so its gain is not due to augmentation alone. The biharmonic baseline is close overall and better
on large holes (`torn`, `aborted_scan`), see [BASELINES.md](BASELINES.md).

## Figures for the presentation

Made by `python -m hackathon.inpainting.make_figures` from the saved test predictions (no model run).
Examples are representative: the image at the median hybrid PSNR of its damage type.

| Figure | Shows |
|---|---|
| [`figures/examples.png`](figures/examples.png) | clean, damaged, hybrid reconstruction, predicted uncertainty and true error for 4 damage types |
| [`figures/large_holes.png`](figures/large_holes.png) | interpolation, biharmonic, diffusion and hybrid side by side on large holes |
| [`figures/psnr_by_damage.png`](figures/psnr_by_damage.png) | PSNR per damage type and method |
| [`figures/calibration.png`](figures/calibration.png) | promised against observed coverage of the uncertainty (diffusion, hybrid) |
| [`sweep_lines.png`](sweep_lines.png) | quality against the share of rows scanned |
| [`next_frame.png`](next_frame.png) | next-frame row selection on the test time-lapse, frame by frame |

## Layout

| Path | Content |
|---|---|
| `inpainting/data.py` | image loading and random damage on the fly (shared by both models) |
| `inpainting/model.py`, `train.py`, `predict.py` | probabilistic U-Net, its training and prediction + uncertainty calibration |
| `inpainting/diffusion.py`, `train_diffusion.py`, `predict_diffusion.py` | diffusion model, its training and prediction (draws → mean + std) |
| `inpainting/augment.py` | data augmentation (`--aug` in both trainings), see below |
| `inpainting/make_augmented_dataset.py` | writes an augmented copy of the train split to disk |
| `run_diffusion.sh` | full unattended diffusion run: train → calibrate → predict test → evaluate |
| `inpainting/baselines.py` | inpainting without learning (interpolation, nearest, biharmonic), see [BASELINES.md](BASELINES.md) |
| `inpainting/hybrid.py` | blend of the diffusion model and the biharmonic fill by distance to the measured pixels (best so far) |
| `inpainting/make_figures.py` | the presentation figures in `figures/` |
| `inpainting/next_frame.py` | challenge 1.3: which rows to scan in the next frame of a time-lapse, see [NEXT-FRAME.md](NEXT-FRAME.md) |
| `inpainting/sweep_lines.py` | how few scan lines are enough: quality against the share of rows scanned, see below |

Run every command from the repository root, e.g.
`uv run python -m hackathon.inpainting.train_diffusion --out runs/diffusion`.
Outputs go to `runs/` (ignored by git).

## How few scan lines are enough?

`sweep_lines.py` keeps only 1 row in k of clean test images (k = 2, 3, 4, 6, 8, 12, 16), with
several skipping patterns, reconstructs them with one or more trained models and scores the
missing pixels with the official metrics. A linear interpolation between the kept rows is scored
as a baseline. No training needed.

```bash
python -m hackathon.inpainting.sweep_lines --ckpt runs/diffusion_aug/best.pt --ckpt runs/unet_b32/best.pt \
       --patterns regular,random,pixels --out runs/sweep_lines
```

| Pattern | What is scanned |
|---|---|
| `regular` | every k-th row (plain undersampled scan) |
| `random` | the same number of rows, drawn at random |
| `pixels` | the same share of pixels, drawn at random (sparse scan) |

Outputs in `--out`: `results.csv` (one line per image, pattern, k and method; a stopped run resumes
from it), `summary.csv` / `summary.md` (means, and the fewest rows that still reach
`--target-psnr 35` / `--target-ssim 0.9`) and `sweep.png` (PSNR, SSIM, gradient correlation and
coverage against the % of rows scanned). Defaults: 100 test images, 8 diffusion draws x 25 steps.
The uncertainty uses the `calibration.json` next to each checkpoint, fitted on the normal val
damage: the coverage curve shows whether it still holds with far fewer rows.

**Result** ([SWEEP-LINES.md](SWEEP-LINES.md)): with 1 row in 8 scanned (a scan about 8 times faster),
the diffusion model still reconstructs the missing pixels at 39.6 dB / SSIM 0.979 with a calibrated
uncertainty. It beats linear interpolation down to 1 row in 8–12 (+1 dB on rows, +2–3 dB on sparse
pixels), and evenly spaced rows beat random rows at every level.

## Which rows to scan in the next frame (challenge 1.3)

`next_frame.py` simulates a live scan of whole time-lapse sessions with 1 row in 8 or 16 per frame,
each frame rebuilt from its own rows and the previous reconstruction. **Result**
([NEXT-FRAME.md](NEXT-FRAME.md)): scanning evenly spaced rows shifted by one row each frame is the
best policy (+1.3 to +1.7 dB over fixed rows); reusing the previous frame only where a local trust map
confirms it adds up to +0.8 dB when rows are scarce, while copying it blindly loses 2 to 6 dB. Test
session: 42.6 dB at 1 row in 8, 40.2 dB at 1 in 16. Targeting the rows with the largest change does not
beat evenly spread rows on average but protects the worst frames.

## Data augmentation

Off by default. `--aug` in `train.py` / `train_diffusion.py` (or `TRAIN_ARGS="--aug"` for
`run_diffusion.sh`) augments each clean image before the random damage is added:

| Transform | Default | Why it is plausible for a raster scan |
|---|---|---|
| horizontal flip | 50 % | same as scanning right-to-left; lines stay lines |
| vertical flip | 50 % | lines in reverse order; cells have no "up" |
| small rotation + mild zoom | 50 % of draws, ±10°, ×0.85–1.2 | cells have any orientation; kept small so scan streaks stay nearly horizontal and the pixel noise is barely smoothed |
| random crop | always | a part of an image is still a realistic image |

The damage mask is drawn afterwards and never rotated: missing lines stay along the scan.

Left out on purpose, after measuring the training images:

- **quarter turns:** the images are anisotropic. From one line to the next they vary ~1.9×
  more than within a line (drift, line jumps, streaks along the fast axis), so a 90° turn
  creates vertical streaks that never occur on the instrument, and reconstructing missing
  lines relies on exactly that line-to-line behaviour.
- **contrast / brightness:** every image is already stretched to the full [0, 1] range, so a
  gain only saturates pixels (13 % on average) and adds nothing.

Settings: `--aug-angle`, `--aug-zoom MIN MAX`, `--aug-affine` (share of rotated/zoomed draws).

### Augmented dataset on disk

```
python -m hackathon.inpainting.make_augmented_dataset --copies 4 --include-original
```

writes `data/augmented/train/` (ignored by git): each clean training image plus 4 augmented
copies with the same size, bit depth and file type as the source, and a `manifest.csv` with the
source image and the transform of each copy (flips, angle, zoom, centre). Same `--seed` = same
dataset. With the full-size output (`--size same`) the zoom is never below 1 and a rotation
needs some zoom-in to avoid empty corners (×1.14 median); `--size 128x128` gives crops instead.
The images can then be damaged with the starter kit, e.g.
`python scar.py data/augmented/train data/augmented_scarred/train --recipe afm_scan`.
Only augment the train split: augmented val/test images would no longer measure real data.
