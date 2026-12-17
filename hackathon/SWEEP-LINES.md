# How few scan lines are enough?

Challenge 1.3 asks for "the best reconstruction from the fewest scanned lines" and for "how the
skipping pattern and the amount skipped affect the reconstruction". This sweep answers both with
the trained models, no new training.

Script: [`inpainting/sweep_lines.py`](inpainting/sweep_lines.py). Run on a Mac Studio (MPS) on
17 Dec 2026, about 1 h.

```bash
python -m hackathon.inpainting.sweep_lines --ckpt runs/diffusion_aug/best.pt --ckpt runs/unet_b32/best.pt \
       --patterns regular,random,pixels --out runs/sweep_lines
```

## Setup

- **Images:** all 92 clean test images (sessions never seen in training).
- **Amount scanned:** 1 row kept in k, for k = 2, 3, 4, 6, 8, 12, 16 (50 % down to 6.25 % of the rows).
  For reference, the hardest official line damage, `undersampled_4x`, keeps 1 row in 4.
- **Patterns:**
  - `regular`: every k-th row, random start row;
  - `random`: the same number of rows, drawn at random;
  - `pixels`: the same share of pixels, drawn at random (sparse scan).
- **Methods**, all on the same masks:
  - `diffusion_aug`: the [diffusion model with augmentation](DIFFUSION-14.6m.md#run-2-with-data-augmentation-best-so-far),
    8 draws x 25 steps, median;
  - `unet_b32`: the [probabilistic U-Net](UNET-7.85m.md);
  - `interp`: linear interpolation between the kept rows (nearest measured pixel for `pixels`), the
    baseline any model has to beat.
- **Scores:** official `evaluate.py` metrics on the missing pixels; uncertainty calibrated with each
  model's `calibration.json`, fitted on the normal val damage.

![Quality against the share of rows scanned](sweep_lines.png)

## PSNR on the missing pixels (dB)

| Rows scanned | 50 % | 33 % | 25 % | 17 % | 12.5 % | 8.3 % | 6.25 % |
|---|---|---|---|---|---|---|---|
| **diffusion, regular** | **42.64** | **42.01** | **41.32** | **40.16** | **39.62** | **37.49** | 35.47 |
| interp, regular | 41.85 | 40.96 | 40.25 | 39.31 | 38.57 | 37.19 | **35.79** |
| U-Net, regular | 39.07 | 38.78 | 39.28 | 37.09 | 33.85 | 28.41 | 25.29 |
| **diffusion, random** | **42.16** | **40.42** | **39.46** | **37.12** | 35.56 | 32.02 | 30.02 |
| interp, random | 40.62 | 39.58 | 38.69 | 36.94 | **35.68** | **32.98** | **31.14** |
| U-Net, random | 37.27 | 34.94 | 33.36 | 29.74 | 27.37 | 24.47 | 22.38 |
| **diffusion, pixels** | **42.10** | **42.19** | **41.35** | **40.63** | **39.84** | **37.99** | 36.08 |
| interp, pixels | 39.24 | 39.02 | 39.01 | 38.46 | 37.84 | 37.33 | **36.52** |
| U-Net, pixels | 32.98 | 32.40 | 32.34 | 32.46 | 31.57 | 28.13 | 25.23 |

Gain of the diffusion model over the interpolation:

| Rows scanned | 50 % | 33 % | 25 % | 17 % | 12.5 % | 8.3 % | 6.25 % |
|---|---|---|---|---|---|---|---|
| regular | +0.8 | +1.0 | +1.1 | +0.9 | +1.0 | +0.3 | −0.3 |
| random | +1.5 | +0.8 | +0.8 | +0.2 | −0.1 | −1.0 | −1.1 |
| pixels | +2.9 | +3.2 | +2.3 | +2.2 | +2.0 | +0.7 | −0.4 |

## Diffusion model: structure, sharpness and uncertainty

| Rows scanned | 50 % | 33 % | 25 % | 17 % | 12.5 % | 8.3 % | 6.25 % |
|---|---|---|---|---|---|---|---|
| SSIM, regular (interp) | 0.995 (0.995) | 0.990 (0.989) | 0.988 (0.987) | 0.983 (0.981) | 0.979 (0.976) | 0.965 (0.965) | 0.948 (0.956) |
| gradient corr., regular (interp) | 0.805 (0.794) | 0.721 (0.680) | 0.662 (0.619) | 0.564 (0.538) | 0.549 (0.515) | 0.461 (0.466) | 0.415 (0.441) |
| gradient corr., pixels (interp) | 0.684 (0.644) | 0.706 (0.647) | 0.639 (0.584) | 0.608 (0.531) | 0.602 (0.502) | 0.525 (0.427) | 0.485 (0.385) |
| coverage 90 %, regular | 0.849 | 0.874 | 0.887 | 0.874 | 0.928 | 0.958 | 0.955 |
| coverage 90 %, random | 0.860 | 0.878 | 0.895 | 0.924 | 0.933 | 0.930 | 0.931 |
| coverage 90 %, pixels | 0.894 | 0.920 | 0.945 | 0.974 | 0.982 | 0.983 | 0.980 |

Fewest rows whose mean still reaches PSNR ≥ 35 dB and SSIM ≥ 0.9: 1 row in 16 for the diffusion
model with `regular` rows or `pixels`, 1 in 8 with `random` rows (PSNR). The interpolation reaches
the same thresholds; the U-Net only 1 in 6 (`regular`).

## What it tells us

- **1 row in 8 is enough for a good reconstruction**: 39.6 dB and SSIM 0.979 on the missing pixels
  with regular rows, i.e. a scan **about 8 times faster**. Up to 1 row in 4 the reconstruction is
  nearly perfect (SSIM ≥ 0.988).
- **The diffusion model beats the interpolation down to 1 row in 8–12** (regular rows, about +1 dB)
  and by **2–3 dB on sparse pixels**, where the holes must be filled in both directions. It also draws
  sharper texture (higher gradient correlation, on sparse pixels at every level).
- **Beyond 1 row in 12 it falls slightly behind the interpolation** (less than 1.1 dB). It never saw
  such sparse scans in training (sparsest: 1 row in 6): training with sparser masks should fix this.
- **Regular rows beat random rows** at every level (39.6 against 35.6 dB at 1 in 8): random rows
  leave runs of several missing rows. For a line-skipping scan, keep the rows evenly spaced.
- **The uncertainty stays calibrated** (coverage 0.85–0.98 for a 0.90 target), though fitted on
  other damage. With very few rows it is slightly too cautious, which is the safe side. The
  interpolation gives no uncertainty at all: this is what lets us decide where to rescan.
- **The U-Net collapses on sparse scans** (25 dB at 1 in 16, far below the interpolation): the
  diffusion model generalises much better outside the training damage.

## Limits

- Averages over 92 images: images with structures finer than the row spacing cannot be
  reconstructed faithfully by any method.
- Simulated: rows are removed from complete scans. On the instrument, the time saved also depends
  on tip moves and settling between skipped rows.
- These evenly spread masks are the most favourable case for interpolation. On large holes
  (`torn`, `aborted_scan`, `detector_dust`) there is no neighbouring row to copy and the gap between
  the model and interpolation should be much larger (not measured yet).

## Next steps

1. Train with sparser masks (down to 1 row in 16) to keep the lead at very low sampling.
2. Score the interpolation on the official damage of the test set, for the large-hole comparison.
3. Choose which rows to scan in the next frame from the uncertainty of the previous one
   (challenge 1.3).
