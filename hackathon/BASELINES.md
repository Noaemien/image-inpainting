# Baselines without learning, on the official test damage

Does the diffusion model beat classic inpainting, especially on large holes? Three methods with no
training, scored with `evaluate.py` on the same 736 test images (8 damage types x 92) as the models.

Script: [`inpainting/baselines.py`](inpainting/baselines.py) (CPU, about 9 min for the 736 images).

```bash
python -m hackathon.inpainting.baselines --manifest data/scarred/test/manifest.csv --out runs/baselines
python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/baselines/biharmonic/recon
python -m hackathon.inpainting.baselines --by-label runs/baselines/biharmonic/recon/evaluation.csv
```

| Method | What it does |
|---|---|
| `interp` | linear interpolation down each column between measured pixels, constant past the last one |
| `nearest` | value of the nearest measured pixel |
| `biharmonic` | smoothest fill of each hole that joins its borders (biharmonic equation, scikit-image) |

## Overall (missing pixels)

| Metric | interp | nearest | biharmonic | U-Net | **Diffusion + aug** | Better |
|---|---|---|---|---|---|---|
| PSNR | 36.86 dB | 36.13 dB | 40.14 dB | 35.06 dB | **40.37 dB** | higher |
| SSIM | 0.929 | 0.942 | **0.952** | 0.868 | 0.949 | higher |
| Pearson | 0.930 | 0.940 | **0.972** | 0.944 | 0.962 | higher |
| NRMSE | 0.026 | 0.024 | **0.014** | 0.025 | 0.017 | lower |
| gradient correlation | 0.625 | 0.619 | 0.741 | 0.642 | **0.744** | higher |
| distribution distance | 0.0073 | 0.0055 | **0.0032** | 0.013 | 0.0052 | lower |
| spectrum error | 0.146 | 0.130 | 0.108 | 0.129 | **0.101** | lower |
| uncertainty | none | none | none | yes | **yes, calibrated (0.893)** | |

## PSNR by damage type (dB)

| Damage | Missing | interp | nearest | biharmonic | U-Net | **Diffusion + aug** | Diffusion − biharmonic |
|---|---|---|---|---|---|---|---|
| `aborted_scan` (bottom cut off) | 29 % | 27.41 | 27.36 | **33.22** | 28.08 | 29.94 | **−3.3** |
| `torn` (large holes) | 18 % | 27.97 | 29.51 | **34.86** | 25.66 | 32.63 | **−2.2** |
| `structured_lines` | 26 % | 31.35 | 37.59 | 41.07 | 36.10 | **43.71** | +2.6 |
| `undersampled_4x` | 75 % | 40.37 | 36.99 | 40.95 | 39.95 | **42.69** | +1.7 |
| `pixel_dropouts` | 9 % | 44.78 | 41.31 | 44.95 | 39.46 | **46.08** | +1.1 |
| `afm_scan` | 16 % | 43.25 | 39.99 | 43.27 | 39.85 | **44.20** | +0.9 |
| `detector_dust` | 17 % | 39.26 | 37.86 | 42.35 | 33.34 | **43.08** | +0.7 |
| `undersampled_2x` | 50 % | 40.38 | 38.32 | 40.46 | 38.01 | **40.59** | +0.1 |

On the two large-hole types the biharmonic fill also has the better SSIM (`torn` 0.926 against 0.908,
`aborted_scan` 0.734 against 0.723) and the better gradient correlation (0.59 against 0.53, 0.57
against 0.50).

## What it tells us

- **Biharmonic inpainting is a strong baseline**: with no training it is only 0.2 dB below the
  diffusion model overall, and ahead on SSIM, Pearson, NRMSE and distribution distance.
- **The diffusion model wins on thin and scattered damage** (lines, dropouts, dust, undersampling):
  +0.7 to +2.6 dB over biharmonic, with sharper texture and a better spectrum.
- **It loses on large holes, the opposite of what we expected**: −2.2 dB on `torn`, −3.3 dB on
  `aborted_scan`. Far from any measured pixel, the best guess for PSNR is a smooth one: biharmonic
  fades smoothly from the borders, while the median of 16 diffusion draws still carries invented
  texture and drifts in level over a large region.
- **What only the models give is the uncertainty**: the baselines give no confidence map. The diffusion
  std is calibrated (coverage 0.893) and is largest exactly in these large holes.

## Hybrid: diffusion + biharmonic (best so far)

Script: [`inpainting/hybrid.py`](inpainting/hybrid.py). Diffusion near the measured pixels,
blended with the biharmonic fill further inside the holes:

    reconstruction = (1 − w) × diffusion + w × biharmonic,   w = clip(d / width, 0, max_w)

with `d` the distance (px) to the nearest measured pixel. The blend is **chosen on the val set only**
(grid search on mean PSNR): `start 0, width 16, max weight 0.5`, i.e. the biharmonic share grows from
0 at the border to 50 % from 8 px inside a hole. The diffusion std is kept and rescaled by one
factor fitted on val (1.003: no change needed). Then applied once to the test set.

```bash
python -m hackathon.inpainting.baselines --manifest data/scarred/val/manifest.csv --out runs/baselines_val --methods biharmonic
python -m hackathon.inpainting.hybrid \
    --val-manifest data/scarred/val/manifest.csv --val-diff runs/diffusion_aug/pred_val \
    --val-bih runs/baselines_val/biharmonic/recon \
    --test-manifest data/scarred/test/manifest.csv --test-diff runs/diffusion_aug/pred_test \
    --test-bih runs/baselines/biharmonic/recon --out runs/hybrid
python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/hybrid/recon --uncertainty runs/hybrid/std
```

Test set, missing pixels:

| Metric | biharmonic | Diffusion + aug | **Hybrid** |
|---|---|---|---|
| PSNR | 40.14 dB | 40.37 dB | **41.00 dB** |
| SSIM | 0.952 | 0.949 | **0.962** |
| Pearson | 0.972 | 0.962 | **0.974** |
| NRMSE | 0.0144 | 0.0165 | **0.0140** |
| gradient correlation | 0.741 | 0.744 | **0.758** |
| distribution distance | **0.0032** | 0.0052 | 0.0037 |
| spectrum error | 0.108 | **0.101** | 0.102 |
| uncertainty vs error | – | **0.582** | 0.564 |
| coverage 90 % | – | 0.893 | **0.908** |

| Damage | biharmonic | Diffusion + aug | **Hybrid** | SSIM diff. → hybrid |
|---|---|---|---|---|
| `aborted_scan` | **33.22** | 29.94 | 33.05 | 0.723 → **0.805** |
| `torn` | **34.86** | 32.63 | 34.47 | 0.908 → **0.930** |
| `structured_lines` | 41.07 | **43.71** | 43.65 | 0.992 → 0.992 |
| `undersampled_4x` | 40.95 | **42.69** | **42.69** | 0.989 → 0.989 |
| `pixel_dropouts` | 44.95 | **46.08** | **46.08** | 0.998 → 0.998 |
| `afm_scan` | 43.27 | **44.20** | **44.20** | 0.997 → 0.997 |
| `detector_dust` | 42.35 | 43.08 | **43.26** | 0.988 → 0.988 |
| `undersampled_2x` | 40.46 | 40.59 | **40.61** | 0.995 → 0.995 |

- **Best of both**: the hybrid keeps the diffusion scores on thin damage (the holes are too narrow
  for the biharmonic share to grow) and recovers almost all of the biharmonic gain on large holes
  (+3.1 dB on `aborted_scan`, +1.8 dB on `torn` over the diffusion model).
- **+0.63 dB over the diffusion model overall**, the best on 6 of 9 metrics, and the best SSIM on
  large holes of all methods (0.805 on `aborted_scan`).
- **The uncertainty stays calibrated** (coverage 0.908) with the diffusion std unchanged.
- Costs only a biharmonic fill per image (about 0.7 s on CPU), no training.
- On val the gain was smaller (+0.1 dB over the diffusion model, which already did better there
  relative to biharmonic: 37.34 against 36.19 dB). The blend was fixed on val before looking at the
  test, so the test score is fair, but the size of the gain may vary with the images.

## Next steps

1. **Residual diffusion**: start from the biharmonic fill and let the model only add the missing
   detail, so it keeps the smooth level of large holes.
2. Train with more large-hole and cut-off damage, and on larger crops than 128x128 (an
   `aborted_scan` hole is often taller than a training crop).
