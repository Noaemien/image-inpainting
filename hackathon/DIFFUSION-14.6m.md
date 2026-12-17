# Hackathon: conditional diffusion model (14.6 M parameters)

Second model for challenge 1.2 / 1.3 "Fill the Gaps" (see [`PROBLEM.md`](../PROBLEM.md)), after the
[probabilistic U-Net](UNET-7.85m.md). A diffusion model draws **several plausible fills** of the holes
of a damaged SPM/SICM image: their **mean is the reconstruction** and their **standard deviation is the
per-pixel uncertainty**.

Developed on branch `feat/diffusion`, now in `main`. Code: [`hackathon/inpainting/`](inpainting/).
Commands run from the repository root.

---

## Results on the test set (736 images, never seen during training)

Model `diffusion` (`--base 32`, 14.6 M parameters), EMA weights of epoch 95 of 120, trained in 76 minutes
on a Mac Studio (MPS). **8 draws x 25 DDIM steps** per image, reconstruction = mean of the draws,
uncertainty = std of the draws with the distance calibration fitted on val.
Scores from the official `evaluate.py`, **on the missing pixels only**.

| Metric | U-Net | **Diffusion** | Better |
|---|---|---|---|
| PSNR | 35.06 dB | **39.81 dB** | higher |
| SSIM | 0.868 | **0.940** | higher (max 1) |
| Pearson | 0.944 | **0.957** | higher (max 1) |
| NRMSE | 0.025 | **0.018** | lower |
| gradient correlation | 0.642 | **0.734** | higher (max 1) |
| distribution distance | 0.013 | **0.0065** | lower |
| spectrum error (whole image) | 0.129 | **0.105** | lower |
| uncertainty vs error | 0.419 | **0.607** | higher (max 1) |
| coverage 90 % | 0.923 | 0.852 | close to 0.90 |

The U-Net coverage used one global calibration factor, the diffusion one the distance calibration:
that row compares two calibration methods as well as two models.

### By damage type

| Damage | Missing | PSNR U-Net → Diff. | SSIM U-Net → Diff. | gradient corr. U-Net → Diff. | uncert. vs error | coverage 90 % U-Net → Diff. |
|---|---|---|---|---|---|---|
| `detector_dust` | 17 % | 33.34 → **42.62** | 0.802 → **0.986** | 0.531 → **0.771** | 0.599 | 0.845 → 0.875 |
| `structured_lines` | 26 % | 36.10 → **42.93** | 0.916 → **0.992** | 0.767 → **0.885** | 0.702 | 0.941 → 0.850 |
| `pixel_dropouts` | 9 % | 39.46 → **45.92** | 0.983 → **0.998** | 0.859 → **0.938** | 0.662 | 0.977 → 0.838 |
| `torn` (large holes) | 18 % | 25.66 → **30.84** | 0.655 → **0.878** | 0.327 → **0.482** | 0.589 | 0.755 → 0.859 |
| `afm_scan` | 16 % | 39.85 → **44.12** | 0.982 → **0.997** | 0.827 → **0.857** | 0.621 | 0.980 → 0.843 |
| `undersampled_4x` (1 row in 4 kept) | 75 % | 39.95 → **42.59** | 0.972 → **0.988** | 0.798 → **0.830** | 0.624 | 0.982 → 0.875 |
| `undersampled_2x` | 50 % | 38.01 → **40.52** | 0.978 → **0.994** | **0.655** → 0.598 | 0.427 | 0.981 → 0.834 |
| `aborted_scan` | 29 % | 28.08 → **28.93** | 0.656 → **0.687** | 0.373 → **0.511** | 0.628 | 0.923 → 0.838 |

### What it tells us

- **Better on every damage type in PSNR and SSIM**, and on 7 of 8 in sharpness. The diffusion model
  does not trade accuracy for realism here: PSNR/SSIM *and* gradient / distribution / spectrum all improve.
- **Medium-size holes gain the most** (`detector_dust` +9.3 dB, `structured_lines` +6.8 dB,
  `pixel_dropouts` +6.5 dB): where the U-Net filled in a blurry average, the diffusion model rebuilds
  the structure (SSIM 0.80 → 0.99 on `detector_dust`).
- **Large holes improve a lot** (`torn` +5.2 dB, SSIM 0.66 → 0.88), which was the goal of this model.
- **`aborted_scan` is still the weak point** (+0.9 dB only): a whole block is missing at the bottom with
  nothing measured below it, so the model can draw a plausible texture (gradient 0.37 → 0.51) but
  cannot know the true content.
- **Only regression: sharpness on `undersampled_2x`** (0.655 → 0.598) while its PSNR goes up 2.5 dB.
  Averaging 8 draws probably smooths the edges between two measured rows a little.
- **The uncertainty is far more useful** (uncertainty vs error 0.42 → 0.61) and **evenly calibrated**:
  coverage stays between 0.83 and 0.88 for every damage type, where the U-Net went from 0.76 to 0.98.
  It is slightly overconfident everywhere, which more draws or a slightly wider calibration should fix.

---

## Run 2: with data augmentation (best so far)

Same model (14.6 M parameters), trained from scratch on the code with the "stabilize training" fix
(standardisation by the measured pixels returned by the dataset) and **data augmentation on**
(`--aug`: flips, ±10° rotation, zoom ×0.85–1.2, see [README](README.md#data-augmentation)).
Mac Studio (MPS), about 36 s per epoch, run on 16–17 Dec 2026.

```bash
OUT=runs/diffusion_aug TRAIN_ARGS="--aug" PY=".venv/bin/python" nohup caffeinate -i bash hackathon/run_diffusion.sh > /dev/null 2>&1 &
```

| Setting | Run 1 | **Run 2** |
|---|---|---|
| code | before "stabilize training" | after "stabilize training" |
| augmentation | no | **yes** |
| epochs x random crops | 120 x 4000 | 200 x 4000 |
| draws x DDIM steps per image | 8 x 25 | 16 x 25 |
| reconstruction | mean of the draws | median of the draws |
| std calibration | distance, fitted on val | distance, fitted on val |

Test set (736 images), missing pixels only:

| Metric | U-Net | Diffusion run 1 | **Diffusion run 2 (+ aug)** | Better |
|---|---|---|---|---|
| PSNR | 35.06 dB | 39.81 dB | **40.37 dB** | higher |
| SSIM | 0.868 | 0.940 | **0.949** | higher (max 1) |
| Pearson | 0.944 | 0.957 | **0.962** | higher (max 1) |
| NRMSE | 0.025 | 0.018 | **0.0165** | lower |
| gradient correlation | 0.642 | 0.734 | **0.744** | higher (max 1) |
| distribution distance | 0.013 | 0.0065 | **0.0052** | lower |
| spectrum error (whole image) | 0.129 | 0.105 | **0.101** | lower |
| uncertainty vs error | 0.419 | **0.607** | 0.582 | higher (max 1) |
| coverage 90 % | 0.923 | 0.852 | **0.893** | close to 0.90 |

Whole image (reference): PSNR 46.57 dB, SSIM 0.984.

**What it tells us**

- **Best model so far on accuracy and realism**: +0.56 dB PSNR over run 1, and every structure,
  texture and distribution metric improves a little.
- **The uncertainty is now well calibrated**: coverage 0.852 → 0.893, almost the 0.90 target (16 draws
  give a less noisy std than 8). It points slightly less well at where the errors are
  (uncertainty vs error 0.607 → 0.582).
- **The gain cannot be put on augmentation alone**: code, length and sampling changed too. A run with
  the same settings without `--aug` (`OUT=runs/diffusion_noaug`) is needed for a fair comparison.
- **By damage type** (PSNR run 1 → run 2): `aborted_scan` 28.93 → 29.94, `torn` 30.84 → 32.63,
  `undersampled_2x` 40.52 → 40.59, `undersampled_4x` 42.59 → 42.69, `detector_dust` 42.62 → 43.08,
  `structured_lines` 42.93 → 43.71, `afm_scan` 44.12 → 44.20, `pixel_dropouts` 45.92 → 46.08.
  Every type improves, the large holes most (+1.0 and +1.8 dB). They stay the weak point: a
  biharmonic fill without learning does better there, see [BASELINES.md](BASELINES.md).

**Weights** (not in git, `runs/` is ignored): `runs/diffusion_aug/best.pt` (EMA weights with the lowest
val MSE) and `runs/diffusion_aug/last.pt`, on the Mac Studio that ran it. Use them with
`predict_diffusion.py --ckpt runs/diffusion_aug/best.pt --n-samples 16 --steps 25 --recon median`.

---

## How it works

| File | Role |
|---|---|
| `hackathon/inpainting/diffusion.py` | the denoiser, the diffusion loss, the DDIM sampler, the EMA of the weights |
| `hackathon/inpainting/train_diffusion.py` | trains on the same random damage and 128x128 crops as the U-Net (`data.py`), keeps `best.pt` (EMA weights, lowest val MSE of the sample mean) |
| `hackathon/inpainting/predict_diffusion.py` | N draws per image, writes the reconstruction (mean, median or one draw) and the std map, calibrates the std on val with the same code as the U-Net |
| `hackathon/run_diffusion.sh` | full unattended run: train → calibrate on val → predict test → `evaluate.py`, logged to `runs/diffusion/run.log` |

**Model.** A U-Net denoiser (residual blocks with GroupNorm and SiLU, 4 levels, self-attention at the
lowest resolution) conditioned on the time step. Its input is `[x_t, image x valid, valid]`, it predicts
`v = alpha * noise - sigma * x0` with a cosine schedule (Palette / SR3-style conditional diffusion).

**Only the holes are generated.** Measured pixels are kept clean in `x_t` during training and pasted
back at every sampling step; the loss is computed on the missing pixels only.

**Per-image standardisation.** Before diffusion, each image is shifted and scaled by the mean and std of
its *measured* pixels, so the noise (std 1) is on the same scale as the signal whatever the height range
of the image (16-bit SPM heights often use a narrow band of values).

**Sampling.** DDIM, deterministic (`--eta 0`); each draw starts from a different noise. Draws run as one
batch on the GPU. Reconstruction: `--recon mean` (best PSNR/SSIM, the default), `median`, or `sample`
(one draw: sharpest texture, lower PSNR).

**Uncertainty.** Std of the draws, then the distance calibration of the U-Net doc
(`--calibration-mode distance`): one factor per bin of distance to the nearest measured pixel, fitted
on val so that the truth falls within ±1.645 std on 90 % of the missing pixels.

### Training settings of the run above

| Setting | Value |
|---|---|
| epochs x random crops | 120 x 4000 (30 000 steps of batch 16) |
| learning rate | 2e-4, AdamW, 500 warm-up steps |
| EMA decay | 0.999 |
| validation | every 5 epochs, 32 val images, 4 draws x 20 steps |
| time | about 33 s per epoch on a Mac Studio (MPS), 76 min in all |

### Known issues

- **Very noisy training loss** (0.3 to 68 between epochs). Likely cause: the standardisation uses the
  measured pixels of the 128x128 *crop* during training, but of the *whole image* at prediction. When a
  crop's measured pixels are almost flat, its std is tiny and the hole values blow up in standardised
  units, so a few crops dominate the batch.
- **Validation numbers in `run.log` are not comparable to `evaluate.py`**: the val PSNR there is computed
  from the MSE over all pixels of 32 images (dominated by the worst ones), and the val NLL is huge
  because the raw std of 4 draws is close to 0 on some wrong pixels before calibration.

---

## Reproduce

Data: `data/` (ignored by git), as in the [U-Net doc](UNET-7.85m.md#reproduce).

```bash
# whole run (settings of the results above); every setting is an environment variable
EPOCHS=120 N_SAMPLES=8 STEPS=25 bash hackathon/run_diffusion.sh

# or step by step
uv run python -m hackathon.inpainting.train_diffusion --out runs/diffusion --epochs 120
uv run python -m hackathon.inpainting.predict_diffusion --ckpt runs/diffusion/best.pt --manifest data/scarred/val/manifest.csv --out runs/diffusion/pred_val --n-samples 8 --steps 25 --calibrate --calibration-mode distance
uv run python -m hackathon.inpainting.predict_diffusion --ckpt runs/diffusion/best.pt --manifest data/scarred/test/manifest.csv --out runs/diffusion/pred_test --n-samples 8 --steps 25
uv run python evaluate.py --manifest data/scarred/test/manifest.csv --recon runs/diffusion/pred_test/recon --uncertainty runs/diffusion/pred_test/std

# scores by damage type
uv run python -c "import pandas as pd; d=pd.read_csv('runs/diffusion/pred_test/recon/evaluation.csv'); print(d.groupby('label')[['missing_fraction','PSNR','SSIM','gradient_Pearson','uncertainty_vs_error_Pearson','coverage_90']].mean().round(3).sort_values('PSNR'))"
```

Script options: `EPOCHS`, `SAMPLES` (crops per epoch), `BATCH`, `BASE` (model size), `N_SAMPLES` (draws
per image), `STEPS`, `CAL_MODE`, `OUT`, `SKIP_TRAIN=1` (reuse `$OUT/best.pt`, only predict and score),
`LIMIT` (first N val/test images, for quick tests). It needs a CUDA or Apple (MPS) GPU unless `ALLOW_CPU=1`.

**Overnight on a remote Mac** (through SSH): keep the Mac awake and detach the run from the session,
with no terminal input, or every Python process started after logging out fails at start-up:

```bash
nohup caffeinate -i bash hackathon/run_diffusion.sh > /dev/null 2>&1 < /dev/null &
disown
tail -f runs/diffusion/run.log
```

Cost: training about 75 min on a Mac Studio; prediction is `N_SAMPLES x STEPS` network passes per
image (200 here) for the 568 val and 736 test images.

---

## Next steps

1. **Fix the training standardisation**: use the statistics of the whole image (as at prediction) and
   bound the targets, to calm the loss. Most promising for `aborted_scan` and `torn`.
2. **16 draws** to bring the coverage up to 0.90 and get a less noisy std.
3. **Compare `--recon sample`** (one draw) with the mean: sharper texture against PSNR.
4. **Residual variant**: condition on the U-Net mean and only generate the difference, for faster
   sampling with fewer steps.
5. Choose which lines to scan in the next frame from the uncertainty (challenge 1.3).
