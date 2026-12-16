# Hackathon: probabilistic U-Net (7.85 M parameters)

Our baseline for challenge 1.2 / 1.3 "Fill the Gaps" (see [`PROBLEM.md`](../PROBLEM.md)).
A U-Net takes a damaged SPM/SICM image and its mask and returns, for every image,
**a reconstruction** and **a per-pixel uncertainty map** (standard deviation).

Developed on branch `feat/unet-probabiliste`, now in `main`. Code: [`hackathon/inpainting/`](inpainting/).
Commands run from the repository root. Follow-up model: [diffusion](DIFFUSION-14.6m.md).

---

## Results on the test set (736 images, never seen during training)

Model `unet_b32` (`--base 32`, 7.85 M parameters), best epoch 15 of 40, trained in about 10 minutes
on a Mac Studio (MPS). Scores from the official `evaluate.py`, **on the missing pixels only**.

| Metric | Score | Better |
|---|---|---|
| PSNR | **35.06 dB** | higher |
| SSIM | **0.868** | higher (max 1) |
| Pearson | **0.944** | higher (max 1) |
| NRMSE | 0.025 | lower |
| gradient correlation | 0.642 | higher (max 1) |
| distribution distance | 0.013 | lower |
| spectrum error (whole image) | 0.129 | lower |
| uncertainty vs error | 0.419 | higher (max 1) |
| coverage 90 % | 0.923 | close to 0.90 |

Uncertainty calibrated with **one global factor** (0.666) fitted on val.

### By damage type

| Damage | Missing | PSNR | SSIM | gradient corr. | coverage 90 % |
|---|---|---|---|---|---|
| `undersampled_4x` (1 row in 4 kept) | 75 % | 39.95 | 0.972 | 0.798 | 0.982 |
| `afm_scan` | 16 % | 39.85 | 0.982 | 0.827 | 0.980 |
| `pixel_dropouts` | 9 % | 39.46 | 0.983 | 0.859 | 0.977 |
| `undersampled_2x` | 50 % | 38.01 | 0.978 | 0.655 | 0.981 |
| `structured_lines` | 26 % | 36.10 | 0.916 | 0.767 | 0.941 |
| `detector_dust` | 17 % | 33.34 | 0.802 | 0.531 | 0.845 |
| `aborted_scan` | 29 % | 28.08 | 0.656 | 0.373 | 0.923 |
| `torn` (large holes) | 18 % | 25.66 | 0.655 | 0.327 | 0.755 |

### What it tells us

- **Missing scan lines are almost solved**: 38-40 dB even with 75 % of the rows skipped,
  so a scan could be about 4x faster with little loss.
- **Large holes are the weak point** (`torn`, `aborted_scan`): far from any measured pixel the U-Net
  fills in a blurry average (gradient correlation 0.33-0.37). This is where a diffusion model should help.
- **One global calibration factor is wrong in both directions**: too cautious between measured lines
  (coverage 0.98) and overconfident inside large holes (0.755 for `torn`).
  A distance-based calibration is available below (experimental).

---

## How it works

| File | Role |
|---|---|
| `hackathon/inpainting/data.py` | loads the clean images (`data/split_manifest.csv`), creates **new random damage at every draw** with `scar.py`: random combinations, the 8 val/test recipes and strong undersampling, 2-85 % missing |
| `hackathon/inpainting/model.py` | U-Net (GroupNorm, SiLU, 4 levels) with two outputs: mean and log-variance. Loss: **beta-NLL** (beta = 0.5) on the missing pixels. Picks the device automatically: CUDA > MPS > CPU |
| `hackathon/inpainting/train.py` | trains on random 128x128 crops, scores the fixed `data/scarred/val` set after each epoch, keeps `best.pt` (lowest val MSE) |
| `hackathon/inpainting/predict.py` | reconstructs every image of a `manifest.csv`, writes the reconstruction and the std map, and calibrates the std on val |

Measured pixels are always copied unchanged: the model only fills the holes.
Images are normalised by their dtype maximum (16-bit and 8-bit images are mixed in the data).

### Uncertainty calibration

`--calibrate` on the val set rescales the predicted std so that the truth falls within ±1.645 std on
90 % of the missing pixels.

- **`--calibration-mode global`** (default): one factor for the whole image (the setting used for the results above).
- **`--calibration-mode distance`** (experimental): one factor per bin of distance to the nearest measured
  pixel (1, 2, 3-4, 5-8, 9-16, 17-32, >32 px). Add `--monotone` to force factors to never decrease with distance.

Calibration only changes the std maps: reconstructions and PSNR/SSIM stay the same.

**First test of the distance mode** (weak CPU model stopped at epoch 3, test set, coverage 90 %):

| | global | distance | distance + monotone |
|---|---|---|---|
| coverage 90 %, mean | 0.823 | 0.820 | 0.812 |
| `torn` | 0.596 | **0.712** | 0.635 |
| `aborted_scan` | 0.975 | **0.937** | 0.980 |
| `pixel_dropouts` | 0.262 | 0.225 | 0.216 |
| uncertainty vs error | 0.231 | 0.140 | **0.256** |

No clear winner: distance helps large holes but lowers "uncertainty vs error", and it does not fix
`pixel_dropouts`, whose missing pixels are all 1-2 px from measured data. The miscalibration depends on
the damage *shape* more than on distance alone. To be re-checked with the real `unet_b32` model:

```bash
uv run python -m hackathon.inpainting.predict --ckpt runs/unet_b32/best.pt --manifest data/scarred/val/manifest.csv --out runs/unet_b32/pred_val_dist --calibrate --calibration-mode distance --calibration runs/unet_b32/cal_distance.json
uv run python -m hackathon.inpainting.predict --ckpt runs/unet_b32/best.pt --manifest data/scarred/test/manifest.csv --out runs/unet_b32/pred_test_dist --calibration runs/unet_b32/cal_distance.json
uv run python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/unet_b32/pred_test_dist/recon --uncertainty runs/unet_b32/pred_test_dist/std
```

---

## Reproduce

Data: `data/` (ignored by git) holds `clean/`, `scarred/` and `split_manifest.csv`
from `scripts/prepare_splits.py` and `scar.py`.

```bash
uv sync

# train (~10 min on a Mac Studio)
uv run python -m hackathon.inpainting.train --out runs/unet_b32 --base 32 --epochs 40 --samples 2000

# calibrate the uncertainty on val, then predict test
uv run python -m hackathon.inpainting.predict --ckpt runs/unet_b32/best.pt --manifest data/scarred/val/manifest.csv --out runs/unet_b32/pred_val --calibrate
uv run python -m hackathon.inpainting.predict --ckpt runs/unet_b32/best.pt --manifest data/scarred/test/manifest.csv --out runs/unet_b32/pred_test

# score with the official script
uv run python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/unet_b32/pred_test/recon --uncertainty runs/unet_b32/pred_test/std

# scores by damage type
uv run python -c "import pandas as pd; d=pd.read_csv('runs/unet_b32/pred_test/recon/evaluation.csv'); print(d.groupby('label')[['coverage','PSNR','SSIM','gradient_Pearson','coverage_90']].mean().round(3).sort_values('PSNR'))"
```

Useful options: `--base` (model size: 16 = 2 M, 32 = 7.85 M, 48 = 17.7 M, 64 = 31.4 M parameters),
`--crop`, `--epochs`, `--samples`, `--device`.

---

## Next steps

1. Re-check the distance-based calibration on `unet_b32`; if needed, calibrate on the damage shape
   (e.g. size of the hole each pixel belongs to) rather than distance alone.
2. ~~Diffusion model aimed at large holes (`torn`, `aborted_scan`), with several samples per image
   to estimate the uncertainty.~~ Done: see [DIFFUSION-14.6m.md](DIFFUSION-14.6m.md) (+4.75 dB PSNR on test).
3. Choose which lines to scan in the next frame from the uncertainty and the previous frames.
