# Hackathon work

Our models for challenge 1.2 / 1.3 "Fill the Gaps" ([`PROBLEM.md`](../PROBLEM.md)).
Everything made during the hackathon lives in this folder, apart from the starter kit
(`scar.py`, `evaluate.py`, `data/`, `scripts/prepare_splits.py` at the repository root).

| Model | Doc | Test PSNR | SSIM | gradient corr. | uncertainty vs error | coverage 90 % |
|---|---|---|---|---|---|---|
| Probabilistic U-Net, 7.85 M | [UNET-7.85m.md](UNET-7.85m.md) | 35.06 dB | 0.868 | 0.642 | 0.419 | 0.923 |
| **Conditional diffusion, 14.6 M** | [DIFFUSION-14.6m.md](DIFFUSION-14.6m.md) | **39.81 dB** | **0.940** | **0.734** | **0.607** | 0.852 |

Scores from `evaluate.py` on the 736 test images, missing pixels only.

## Layout

| Path | Content |
|---|---|
| `inpainting/data.py` | image loading and random damage on the fly (shared by both models) |
| `inpainting/model.py`, `train.py`, `predict.py` | probabilistic U-Net, its training and prediction + uncertainty calibration |
| `inpainting/diffusion.py`, `train_diffusion.py`, `predict_diffusion.py` | diffusion model, its training and prediction (draws → mean + std) |
| `run_diffusion.sh` | full unattended diffusion run: train → calibrate → predict test → evaluate |

Run every command from the repository root, e.g.
`uv run python -m hackathon.inpainting.train_diffusion --out runs/diffusion`.
Outputs go to `runs/` (ignored by git).
