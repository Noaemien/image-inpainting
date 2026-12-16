"""Train the probabilistic U-Net.

    python -m hackathon.inpainting.train --epochs 40 --out runs/unet

Training images get fresh random damage at every draw (hackathon/inpainting/data.py).
Validation uses the fixed scarred val set (data/scarred/val) so scores are comparable between runs.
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
from .data import (ROOT, RandomDamageDataset, _seed_worker, clean_paths, normalise, read_image,
                   read_mask, scarred_rows)
from .model import ProbUNet, beta_nll, pick_device, predict


def load_val(manifest, limit):
    rows = scarred_rows(manifest)
    if limit and len(rows) > limit:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit).astype(int)]
    out = []
    for r in rows:
        clean, _ = normalise(read_image(r["clean_path"]))
        scarred, _ = normalise(read_image(r["scarred_path"]))
        valid = (~read_mask(r["mask_path"])).astype(np.float32)
        out.append((scarred, valid, clean))
    return out


@torch.no_grad()
def validate(model, val):
    model.eval()
    mses, nlls = [], []
    for scarred, valid, clean in val:
        recon, std = predict(model, scarred, valid)
        miss = torch.from_numpy(1 - valid).bool()
        if not miss.any():
            continue
        gt = torch.from_numpy(clean)
        err = (recon - gt)[miss]
        s = std[miss].clamp(min=1e-6)
        mses.append(float((err ** 2).mean()))
        nlls.append(float((torch.log(s) + 0.5 * (err / s) ** 2).mean()))
    model.train()
    mse = float(np.mean(mses))
    return {"val_mse": mse, "val_psnr": 10 * math.log10(1 / mse), "val_nll": float(np.mean(nlls))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/unet")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples", type=int, default=1000, help="random training crops per epoch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=32, help="channels of the first U-Net level")
    ap.add_argument("--beta", type=float, default=0.5, help="beta-NLL weight (0 = plain Gaussian NLL)")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--val-manifest", default=str(ROOT / "data/scarred/val/manifest.csv"))
    ap.add_argument("--val-limit", type=int, default=160, help="val images scored per epoch (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    add_aug_args(ap)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    train_ds = RandomDamageDataset(clean_paths("train"), crop=a.crop, samples_per_epoch=a.samples, seed=a.seed,
                                   aug=aug_from_args(a))
    loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, num_workers=a.workers,
                                         worker_init_fn=_seed_worker if a.workers else None,
                                         persistent_workers=a.workers > 0, drop_last=True)
    val = load_val(a.val_manifest, a.val_limit)
    print(f"train: {len(train_ds.images)} clean images, {a.samples} random crops/epoch | val: {len(val)} images")

    device = pick_device(a.device)
    model = ProbUNet(in_ch=2, base=a.base).to(device)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(loader))

    best = float("inf")
    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_loss", "val_mse", "val_psnr", "val_nll", "seconds"])
        for epoch in range(1, a.epochs + 1):
            t0, losses = time.time(), []
            for inp, valid, target in loader:
                inp, valid, target = inp.to(device), valid.to(device), target.to(device)
                mean, logvar = model(torch.cat([inp, valid], 1))
                loss = beta_nll(mean, logvar, target, 1 - valid, beta=a.beta)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
            v = validate(model, val)
            dt = time.time() - t0
            log.writerow([epoch, np.mean(losses), v["val_mse"], v["val_psnr"], v["val_nll"], round(dt, 1)])
            fh.flush()
            ckpt = {"model": model.state_dict(), "base": a.base, "in_ch": 2, "epoch": epoch, **v}
            torch.save(ckpt, out / "last.pt")
            flag = ""
            if v["val_mse"] < best:
                best = v["val_mse"]
                torch.save(ckpt, out / "best.pt")
                flag = "  *best*"
            print(f"epoch {epoch:3d}/{a.epochs}  loss {np.mean(losses):+.4f}  val PSNR {v['val_psnr']:.2f} dB"
                  f"  val NLL {v['val_nll']:+.3f}  ({dt:.0f}s){flag}", flush=True)
    print(f"done. best checkpoint: {out / 'best.pt'}  log: {log_path}")


if __name__ == "__main__":
    main()
