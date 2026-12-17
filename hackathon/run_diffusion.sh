#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  Full diffusion run, unattended: train -> calibrate on val -> predict test -> evaluate.
#    bash hackathon/run_diffusion.sh                 # defaults below
#    EPOCHS=300 OUT=runs/diff_b48 BASE=48 bash hackathon/run_diffusion.sh
#    OUT=runs/diffusion_aug TRAIN_ARGS="--aug" bash hackathon/run_diffusion.sh     # with augmentation
#    # 500-epoch cosine-annealed run (40.96 dB, diffusion_aug_cos500):
#    OUT=runs/diffusion_aug_cos500 EPOCHS=500 TRAIN_ARGS="--aug --sched cosine --lr 2e-4 --lr-min 1e-5 --warmup 500 --save-every 100" bash hackathon/run_diffusion.sh
#  Everything is logged to $OUT/run.log. Stops at the first error.
#  SKIP_TRAIN=1 reuses $OUT/best.pt and only runs calibration, test prediction and evaluation.
#  Refuses to start without a GPU, CUDA or Apple MPS (set ALLOW_CPU=1 to force it).
#  On a Mac, keep it awake for the night:  nohup caffeinate -i bash hackathon/run_diffusion.sh &
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."          # repository root

PY=${PY:-python}
OUT=${OUT:-runs/diffusion}
EPOCHS=${EPOCHS:-200}
SAMPLES=${SAMPLES:-4000}
BATCH=${BATCH:-16}
BASE=${BASE:-32}
WORKERS=${WORKERS:-4}
VAL_LIMIT=${VAL_LIMIT:-32}
N_SAMPLES=${N_SAMPLES:-16}
STEPS=${STEPS:-25}
RECON=${RECON:-median}
CAL_MODE=${CAL_MODE:-distance}
SKIP_TRAIN=${SKIP_TRAIN:-0}
LIMIT=${LIMIT:-0}            # >0: only the first N val/test images (quick tests)
TRAIN_ARGS=${TRAIN_ARGS:-}   # extra training options, e.g. TRAIN_ARGS="--aug" (augmentation)

mkdir -p "$OUT"
# no terminal input: once the SSH session closes, an inherited stdin is a dead descriptor
# and every new Python process dies at start-up ("can't initialize sys standard streams")
exec < /dev/null
exec > >(tee -a "$OUT/run.log") 2>&1

echo "=== $(date)  host $(hostname)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
$PY - <<'EOF'
import os, sys, torch
cuda = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
print(f"torch {torch.__version__}  cuda {cuda}  mps {mps}  " + (torch.cuda.get_device_name(0) if cuda else ""))
if not (cuda or mps) and os.environ.get("ALLOW_CPU") != "1":
    sys.exit("no GPU (CUDA or Apple MPS): stopping (ALLOW_CPU=1 to run anyway)")
EOF

if [ "$SKIP_TRAIN" = "1" ]; then
    echo "=== 1/4 training skipped: using $OUT/best.pt"
else
    echo "=== 1/4 training  ($(date))"
    echo "args: --epochs $EPOCHS --samples $SAMPLES --batch $BATCH --base $BASE --workers $WORKERS --val-limit $VAL_LIMIT $TRAIN_ARGS"
    $PY -m hackathon.inpainting.train_diffusion --out "$OUT" --epochs "$EPOCHS" --samples "$SAMPLES" \
        --batch "$BATCH" --base "$BASE" --workers "$WORKERS" --val-limit "$VAL_LIMIT" $TRAIN_ARGS
fi

echo "=== 2/4 calibration on val  ($(date))"
$PY -m hackathon.inpainting.predict_diffusion --ckpt "$OUT/best.pt" --manifest data/scarred/val/manifest.csv \
    --out "$OUT/pred_val" --n-samples "$N_SAMPLES" --steps "$STEPS" --recon "$RECON" --limit "$LIMIT" \
    --calibrate --calibration-mode "$CAL_MODE"

echo "=== 3/4 prediction on test  ($(date))"
$PY -m hackathon.inpainting.predict_diffusion --ckpt "$OUT/best.pt" --manifest data/scarred/test/manifest.csv \
    --out "$OUT/pred_test" --n-samples "$N_SAMPLES" --steps "$STEPS" --recon "$RECON" --limit "$LIMIT"

echo "=== 4/4 evaluation  ($(date))"
$PY evaluate.py --manifest data/scarred/test/manifest.csv --recon "$OUT/pred_test/recon" \
    --uncertainty "$OUT/pred_test/std"

echo "=== done  ($(date))  results: $OUT/run.log, $OUT/pred_test/recon/evaluation.csv"
