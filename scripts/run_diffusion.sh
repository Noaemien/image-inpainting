#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  Full diffusion run, unattended: train -> calibrate on val -> predict test -> evaluate.
#    bash scripts/run_diffusion.sh                 # defaults below
#    EPOCHS=300 OUT=runs/diff_b48 BASE=48 bash scripts/run_diffusion.sh
#  Everything is logged to $OUT/run.log. Stops at the first error.
#  Refuses to start without a CUDA GPU (set ALLOW_CPU=1 to force it).
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
OUT=${OUT:-runs/diffusion}
EPOCHS=${EPOCHS:-200}
SAMPLES=${SAMPLES:-4000}
BATCH=${BATCH:-16}
BASE=${BASE:-32}
WORKERS=${WORKERS:-4}
VAL_LIMIT=${VAL_LIMIT:-32}
N_SAMPLES=${N_SAMPLES:-16}
STEPS=${STEPS:-50}
CAL_MODE=${CAL_MODE:-distance}
LIMIT=${LIMIT:-0}            # >0: only the first N val/test images (quick tests)

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

echo "=== $(date)  host $(hostname)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
$PY - <<'EOF'
import os, sys, torch
cuda = torch.cuda.is_available()
print(f"torch {torch.__version__}  cuda {cuda}  " + (torch.cuda.get_device_name(0) if cuda else ""))
if not cuda and os.environ.get("ALLOW_CPU") != "1":
    sys.exit("no CUDA GPU: stopping (ALLOW_CPU=1 to run anyway)")
EOF

echo "=== 1/4 training  ($(date))"
$PY -m inpainting.train_diffusion --out "$OUT" --epochs "$EPOCHS" --samples "$SAMPLES" \
    --batch "$BATCH" --base "$BASE" --workers "$WORKERS" --val-limit "$VAL_LIMIT"

echo "=== 2/4 calibration on val  ($(date))"
$PY -m inpainting.predict_diffusion --ckpt "$OUT/best.pt" --manifest data/scarred/val/manifest.csv \
    --out "$OUT/pred_val" --n-samples "$N_SAMPLES" --steps "$STEPS" --limit "$LIMIT" \
    --calibrate --calibration-mode "$CAL_MODE"

echo "=== 3/4 prediction on test  ($(date))"
$PY -m inpainting.predict_diffusion --ckpt "$OUT/best.pt" --manifest data/scarred/test/manifest.csv \
    --out "$OUT/pred_test" --n-samples "$N_SAMPLES" --steps "$STEPS" --limit "$LIMIT"

echo "=== 4/4 evaluation  ($(date))"
$PY evaluate.py --manifest data/scarred/test/manifest.csv --recon "$OUT/pred_test/recon" \
    --uncertainty "$OUT/pred_test/std"

echo "=== done  ($(date))  results: $OUT/run.log, $OUT/pred_test/recon/evaluation.csv"
