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
    ap.add_argument("--lr-min", type=float, default=1e-6, help="minimum LR for cosine schedule")
    ap.add_argument("--sched", choices=["constant", "cosine"], default="cosine",
                    help="LR schedule after linear warm-up")
    ap.add_argument("--warmup", type=int, default=500, help="linear learning-rate warm-up (steps)")
    ap.add_argument("--resume", default=None, help="checkpoint (e.g. last.pt) to resume training from")
    ap.add_argument("--reset-scheduler", action="store_true",
                    help="with --resume: start a fresh cosine cycle over the remaining steps")
    ap.add_argument("--save-every", type=int, default=0,
                    help="save a full resumable snapshot every N epochs (0 = last.pt and best.pt only)")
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
    steps_per_epoch = len(loader)
    total_steps = a.epochs * steps_per_epoch

    def make_scheduler(optimizer, n_steps, warmup_steps):
        warmup_steps = min(max(warmup_steps, 0), n_steps)
        if a.sched == "cosine":
            cos_steps = max(n_steps - warmup_steps, 1)
            cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cos_steps, eta_min=a.lr_min)
            if warmup_steps > 0:
                warm = torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1.0 / max(warmup_steps, 1), total_iters=warmup_steps
                )
                return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cos], milestones=[warmup_steps])
            return cos
        if warmup_steps > 0:
            return torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0 / max(warmup_steps, 1), total_iters=warmup_steps
            )
        return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=0)

    sched = make_scheduler(opt, total_steps, a.warmup)
    start_epoch = 1
    global_step = 0
    best = float("inf")
    resumed = False

    if a.resume:
        rckpt = torch.load(a.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(rckpt.get("raw_model", rckpt["model"]))
        ema.model.load_state_dict(rckpt["model"])
        ema.steps = int(rckpt.get("ema_steps", rckpt.get("step", 0)))
        if "optimizer" in rckpt:
            opt.load_state_dict(rckpt["optimizer"])
            if a.reset_scheduler:
                for pg in opt.param_groups:
                    pg["lr"] = a.lr
                    pg["initial_lr"] = a.lr
        start_epoch = int(rckpt.get("epoch", 0)) + 1
        global_step = int(rckpt.get("step", (start_epoch - 1) * steps_per_epoch))
        best = float(rckpt.get("best", float("inf")))
        rem_steps = max(total_steps - global_step, 1)
        if "scheduler" in rckpt and not a.reset_scheduler and int(rckpt.get("total_steps", total_steps)) == total_steps:
            sched.load_state_dict(rckpt["scheduler"])
        else:
            # Fresh schedule over the remaining steps, restarting from --lr. Starting from the optimizer's
            # current lr instead would leave it stuck near zero: an old checkpoint without optimizer state
            # leaves lr at the first warm-up value (lr / warmup), and a finished cosine ends at --lr-min.
            # Without optimizer state the Adam moments are new, so warm up again first.
            fresh_opt = "optimizer" not in rckpt
            for pg in opt.param_groups:
                pg["lr"] = a.lr
                pg["initial_lr"] = a.lr
            sched = make_scheduler(opt, rem_steps, a.warmup if fresh_opt else 0)
            print(f"resume: built fresh {a.sched} scheduler over {rem_steps} remaining steps "
                  f"(lr {a.lr:.2e} -> {a.lr_min:.2e}{', with warm-up: no optimizer state' if fresh_opt else ''})")
        resumed = True
        print(f"resumed from {a.resume} at epoch {start_epoch - 1} (step {global_step}, best val_mse {best:.6f})")

    log_path = out / "log.csv"
    write_header = not (resumed and log_path.exists() and log_path.stat().st_size > 0)
    with open(log_path, "a" if not write_header else "w", newline="") as fh:
        log = csv.writer(fh)
        if write_header:
            log.writerow(["epoch", "train_loss", "val_mse", "val_psnr", "val_nll", "lr", "seconds"])
        for epoch in range(start_epoch, a.epochs + 1):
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
                global_step += 1
                losses.append(loss.item())

            cur_lr = opt.param_groups[0]["lr"]
            ckpt = {"model": ema.model.state_dict(), "arch": arch, "epoch": epoch,
                    "kind": "diffusion", "sd_eps": a.sd_eps}
            v = {"val_mse": float("nan"), "val_psnr": float("nan"), "val_nll": float("nan")}
            flag = ""
            if epoch % a.val_every == 0 or epoch == a.epochs:
                v = validate(ema.model, val, a.val_samples, a.val_steps, sd_eps=a.sd_eps)
                ckpt.update(v)
                if v["val_mse"] < best:
                    best = v["val_mse"]
                    tmp = out / "best.pt.tmp"
                    torch.save(ckpt, tmp)
                    os.replace(tmp, out / "best.pt")
                    flag = "  *best*"
            full_ckpt = {
                **ckpt,
                "raw_model": model.state_dict(),
                "ema_steps": ema.steps,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "step": global_step,
                "total_steps": total_steps,
                "best": best,
            }
            tmp_last = out / "last.pt.tmp"
            torch.save(full_ckpt, tmp_last)
            os.replace(tmp_last, out / "last.pt")
            if a.save_every > 0 and epoch % a.save_every == 0:
                torch.save(full_ckpt, out / f"epoch_{epoch:04d}.pt")
            dt = time.time() - t0
            log.writerow([epoch, np.mean(losses), v["val_mse"], v["val_psnr"], v["val_nll"], f"{cur_lr:.6e}", round(dt, 1)])
            fh.flush()
            val_txt = (f"  val PSNR {v['val_psnr']:.2f} dB  val NLL {v['val_nll']:+.3f}"
                       if not math.isnan(v["val_mse"]) else "")
            print(f"epoch {epoch:3d}/{a.epochs}  loss {np.mean(losses):.4f}  lr {cur_lr:.2e}{val_txt}  ({dt:.0f}s){flag}", flush=True)
    print(f"done. best checkpoint: {out / 'best.pt'}  log: {log_path}")


if __name__ == "__main__":
    main()
