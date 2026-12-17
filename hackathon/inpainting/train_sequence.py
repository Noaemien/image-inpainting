"""Fine-tune a pretrained DiffUNet for temporal (sequence) inpainting (cond_ch=5).

    python -m hackathon.inpainting.train_sequence \
        --init runs/diffusion_aug_cos500/best.pt --out runs/diffusion_seq --epochs 80 --aug

Starts from a single-frame DiffUNet checkpoint with 3 zero-initialised extra input
channels [prev_aligned, prev1 - prev2, has_prev], so at step 0 it matches the
pretrained single-frame model and smoothly learns to leverage previous frames.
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
from .data import _seed_worker, normalise, read_image
from .diffusion import EMA
from .model import pick_device
from .sequence import (
    SequenceDamageDataset,
    load_pretrained_for_temporal,
    load_sequences,
    temporal_diffusion_loss,
    temporal_predict,
)
from .sweep_lines import scan_mask


def load_val_pairs(limit: int = 24, k: int = 16):
    """Fixed contiguous val pairs with a mix of k=16 lines, torn, and aborted_scan."""
    from scar import RECIPES, make_mask
    runs = load_sequences("val", min_len=2)
    items = []
    for _, seq in runs:
        imgs = [normalise(read_image(p))[0] for _, p in seq]
        for i in range(1, len(imgs)):
            if imgs[i].shape != imgs[i - 1].shape:
                continue
            p2 = imgs[i - 2] if (i >= 2 and imgs[i - 2].shape == imgs[i].shape) else None
            items.append((imgs[i], imgs[i - 1], p2))
    if limit and len(items) > limit:
        idxs = np.linspace(0, len(items) - 1, limit).round().astype(int)
        items = [items[i] for i in idxs]
    val = []
    for i, (curr, p1, p2) in enumerate(items):
        rng = np.random.default_rng(1000 + i)
        kind = i % 3
        if kind == 0:
            miss = scan_mask(curr.shape, "regular", k, rng)
            miss[0, :] = False
            miss[-1, :] = False
        elif kind == 1:
            miss = make_mask(curr.shape, list(RECIPES["torn"]), seed=1000 + i)
        else:
            miss = make_mask(curr.shape, list(RECIPES["aborted_scan"]), seed=1000 + i)
        valid = (~miss).astype(np.float32)
        val.append((curr, valid, p1, p2))
    return val


@torch.no_grad()
def validate(model, val, n: int = 4, steps: int = 20, sd_eps: float = 0.02):
    mses, psnrs = [], []
    for i, (curr, valid, p1, p2) in enumerate(val):
        miss = valid < 0.5
        if not miss.any():
            continue
        rec, _ = temporal_predict(model, curr * valid, valid, prev1=p1, prev2=p2,
                                  n=n, steps=steps, seed=i, recon="median", sd_eps=sd_eps)
        mse = float(((rec - curr)[miss] ** 2).mean())
        mses.append(mse)
        psnrs.append(10 * math.log10(1.0 / max(mse, 1e-12)))
    mean_mse = float(np.mean(mses))
    return {"val_mse": mean_mse, "val_psnr": float(np.mean(psnrs))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="pretrained single-frame DiffUNet checkpoint")
    ap.add_argument("--out", default="runs/diffusion_seq")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5, help="backbone LR")
    ap.add_argument("--stem-lr", type=float, default=1e-3, help="higher LR for stem (new temporal channels)")
    ap.add_argument("--lr-min", type=float, default=2e-6)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--freeze-epochs", type=int, default=5,
                    help="train only stem for the first N epochs before unfreezing all weights")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--p-drop-ctx", type=float, default=0.25)
    ap.add_argument("--p-single", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--val-limit", type=int, default=24)
    ap.add_argument("--val-k", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-samples", type=int, default=4)
    ap.add_argument("--val-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    add_aug_args(ap)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    device = pick_device(a.device)
    model, arch, sd_eps = load_pretrained_for_temporal(a.init, cond_ch=5, dropout=a.dropout)
    model = model.to(device)
    ema = EMA(model, a.ema)
    print(f"loaded {a.init} -> temporal DiffUNet {arch} ({sum(p.numel() for p in model.parameters())/1e6:.2f} M) on {device}")

    train_ds = SequenceDamageDataset(
        "train", crop=a.crop, samples_per_epoch=a.samples, seed=a.seed,
        aug=aug_from_args(a), sd_eps=sd_eps, p_drop_ctx=a.p_drop_ctx, p_single=a.p_single,
    )
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=a.batch, num_workers=a.workers,
        worker_init_fn=_seed_worker if a.workers else None,
        persistent_workers=a.workers > 0, drop_last=True,
    )
    val = load_val_pairs(a.val_limit, k=a.val_k)
    print(f"train: {len(train_ds.samples)} contiguous pairs (+ {len(train_ds.singles)} singles), {a.samples} crops/ep | val: {len(val)} pairs (k={a.val_k})")

    # Baseline epoch-0 val score (should equal single-frame pretrained model)
    v0 = validate(ema.model, val, a.val_samples, a.val_steps, sd_eps=sd_eps)
    print(f"epoch   0/{a.epochs}  (init)  val PSNR {v0['val_psnr']:.2f} dB  val MSE {v0['val_mse']:.6f}", flush=True)

    stem_params = [p for n, p in model.named_parameters() if n.startswith("stem.")]
    body_params = [p for n, p in model.named_parameters() if not n.startswith("stem.")]
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": a.lr},
        {"params": stem_params, "lr": a.stem_lr},
    ], weight_decay=1e-4)
    total_steps = a.epochs * len(loader)
    warm_steps = min(a.warmup, total_steps)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps - warm_steps, 1), eta_min=a.lr_min)
    if warm_steps > 0:
        warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0 / warm_steps, total_iters=warm_steps)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[warm_steps])
    else:
        sched = cos

    best = v0["val_mse"]
    init_ckpt = {"model": ema.model.state_dict(), "arch": arch, "epoch": 0,
                 "kind": "diffusion_seq", "sd_eps": sd_eps, **v0}
    torch.save(init_ckpt, out / "best.pt")

    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "train_loss", "val_mse", "val_psnr", "lr", "seconds"])
        log.writerow([0, float("nan"), v0["val_mse"], v0["val_psnr"], 0.0, 0.0])
        for epoch in range(1, a.epochs + 1):
            freeze = epoch <= a.freeze_epochs
            for name, p in model.named_parameters():
                p.requires_grad_(True if not freeze else name.startswith("stem."))

            t0, losses = time.time(), []
            model.train()
            for inp, valid, target, extra, mu, sd in loader:
                inp, valid, target = inp.to(device), valid.to(device), target.to(device)
                extra, mu, sd = extra.to(device), mu.to(device), sd.to(device)
                loss = temporal_diffusion_loss(model, inp, valid, target, extra, mu=mu, sd=sd, sd_eps=sd_eps)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema.update(model)
                losses.append(loss.item())

            cur_lr = opt.param_groups[0]["lr"]
            ckpt = {"model": ema.model.state_dict(), "arch": arch, "epoch": epoch,
                    "kind": "diffusion_seq", "sd_eps": sd_eps}
            v = {"val_mse": float("nan"), "val_psnr": float("nan")}
            flag = ""
            if epoch % a.val_every == 0 or epoch == a.epochs:
                v = validate(ema.model, val, a.val_samples, a.val_steps, sd_eps=sd_eps)
                ckpt.update(v)
                if v["val_mse"] < best:
                    best = v["val_mse"]
                    tmp = out / "best.pt.tmp"
                    torch.save(ckpt, tmp)
                    os.replace(tmp, out / "best.pt")
                    flag = "  *best*"
            tmp_last = out / "last.pt.tmp"
            torch.save({**ckpt, "raw_model": model.state_dict(), "ema_steps": ema.steps, "best": best}, tmp_last)
            os.replace(tmp_last, out / "last.pt")
            dt = time.time() - t0
            log.writerow([epoch, np.mean(losses), v["val_mse"], v["val_psnr"], f"{cur_lr:.6e}", round(dt, 1)])
            fh.flush()
            ftxt = " [stem]" if freeze else ""
            vtxt = f"  val PSNR {v['val_psnr']:.2f} dB" if not math.isnan(v["val_mse"]) else ""
            print(f"epoch {epoch:3d}/{a.epochs}  loss {np.mean(losses):.4f}  lr {cur_lr:.2e}{ftxt}{vtxt}  ({dt:.0f}s){flag}", flush=True)
    print(f"done. best checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
