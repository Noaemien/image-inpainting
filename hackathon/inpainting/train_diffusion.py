"""Train the conditional diffusion model (hackathon/inpainting/diffusion.py).

    python -m hackathon.inpainting.train_diffusion --epochs 100 --out runs/diffusion

Same data as the U-Net: clean training images with fresh random damage at every draw, 128x128 crops.
Every --val-every epochs the EMA weights draw a few samples on part of the fixed val set; the
checkpoint with the lowest MSE of the sample mean is kept as best.pt (EMA weights).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .augment import add_aug_args, aug_from_args
from .data import ROOT, RandomDamageDataset, _seed_worker, clean_paths
from .diffusion import EMA, DiffUNet, diffusion_loss, predict
from .model import pick_device
from .train import load_val


@torch.no_grad()
def validate(model, val, n, steps, sd_eps=0.02):
    mses, nlls = [], []
    for i, (scarred, valid, clean) in enumerate(val):
        miss = torch.from_numpy(1 - valid).bool()
        if not miss.any():
            continue
        recon, std = predict(model, scarred, valid, n=n, steps=steps, seed=i, recon="mean", sd_eps=sd_eps)
        err = (recon - torch.from_numpy(clean))[miss]
        s = std[miss].clamp(min=1e-6)
        mses.append(float((err ** 2).mean()))
        nlls.append(float((torch.log(s) + 0.5 * (err / s) ** 2).mean()))
    mse = float(np.mean(mses))
    return {"val_mse": mse, "val_psnr": 10 * math.log10(1 / mse), "val_nll": float(np.mean(nlls))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/diffusion")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--samples", type=int, default=4000, help="random training crops per epoch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500, help="linear learning-rate warm-up (steps)")
    ap.add_argument("--base", type=int, default=32, help="channels of the first U-Net level")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of the weights")
    ap.add_argument("--sd-eps", type=float, default=0.02, help="std floor for full-image standardisation")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--val-manifest", default=str(ROOT / "data/scarred/val/manifest.csv"))
    ap.add_argument("--val-limit", type=int, default=32, help="val images sampled per validation (0 = all)")
    ap.add_argument("--val-every", type=int, default=5, help="validate every N epochs (sampling is slow)")
    ap.add_argument("--val-samples", type=int, default=4, help="draws per val image")
    ap.add_argument("--val-steps", type=int, default=20, help="sampling steps during validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    add_aug_args(ap)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    train_ds = RandomDamageDataset(clean_paths("train"), crop=a.crop, samples_per_epoch=a.samples,
                                   seed=a.seed, aug=aug_from_args(a), return_stats=True, sd_eps=a.sd_eps)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, num_workers=a.workers,
                                         worker_init_fn=_seed_worker if a.workers else None,
                                         persistent_workers=a.workers > 0, drop_last=True)
    val = load_val(a.val_manifest, a.val_limit)
    print(f"train: {len(train_ds.images)} clean images, {a.samples} random crops/epoch | val: {len(val)} images")

    device = pick_device(a.device)
    arch = {"cond_ch": 2, "base": a.base, "depth": a.depth, "dropout": a.dropout}
    model = DiffUNet(**arch).to(device)
    ema = EMA(model, a.ema)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / max(a.warmup, 1)))

    best = float("inf")
    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_loss", "val_mse", "val_psnr", "val_nll", "seconds"])
        for epoch in range(1, a.epochs + 1):
            t0, losses = time.time(), []
            model.train()
            for inp, valid, target, mu, sd in loader:
                inp, valid, target = inp.to(device), valid.to(device), target.to(device)
                mu, sd = mu.to(device), sd.to(device)
                loss = diffusion_loss(model, inp, valid, target, mu=mu, sd=sd, sd_eps=a.sd_eps)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update(model)
                losses.append(loss.item())

            ckpt = {"model": ema.model.state_dict(), "arch": arch, "epoch": epoch,
                    "kind": "diffusion", "sd_eps": a.sd_eps}
            v = {"val_mse": float("nan"), "val_psnr": float("nan"), "val_nll": float("nan")}
            flag = ""
            if epoch % a.val_every == 0 or epoch == a.epochs:
                v = validate(ema.model, val, a.val_samples, a.val_steps, sd_eps=a.sd_eps)
                ckpt.update(v)
                if v["val_mse"] < best:
                    best = v["val_mse"]
                    torch.save(ckpt, out / "best.pt")
                    flag = "  *best*"
            torch.save(ckpt, out / "last.pt")
            dt = time.time() - t0
            log.writerow([epoch, np.mean(losses), v["val_mse"], v["val_psnr"], v["val_nll"], round(dt, 1)])
            fh.flush()
            val_txt = (f"  val PSNR {v['val_psnr']:.2f} dB  val NLL {v['val_nll']:+.3f}"
                       if not math.isnan(v["val_mse"]) else "")
            print(f"epoch {epoch:3d}/{a.epochs}  loss {np.mean(losses):.4f}{val_txt}  ({dt:.0f}s){flag}", flush=True)
    print(f"done. best checkpoint: {out / 'best.pt'}  log: {log_path}")


if __name__ == "__main__":
    main()
