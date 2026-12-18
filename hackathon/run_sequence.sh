#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  Full temporal sequence diffusion run, unattended:
#    1. fine-tune DiffUNet (cond_ch=5) from a single-frame checkpoint
#    2. calibrate uncertainty on val
#    3. predict full scarred test set
#    4. evaluate with official evaluate.py
#    5. run closed-loop next-frame rollout on contiguous test runs
#
#  Example (reproduces diffusion_seq_v2):
#    INIT=runs/diffusion_aug_cos500/best.pt OUT=runs/diffusion_seq_v2 \
#    PY=.venv/bin/python bash hackathon/run_sequence.sh
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
INIT=${INIT:-runs/diffusion_aug_cos500/best.pt}
OUT=${OUT:-runs/diffusion_seq_v2}
EVAL_OUT=${EVAL_OUT:-runs/eval_sequence_v2}
EPOCHS=${EPOCHS:-100}
SAMPLES=${SAMPLES:-2000}
BATCH=${BATCH:-16}
LR=${LR:-5e-5}
STEM_LR=${STEM_LR:-1e-3}
LR_MIN=${LR_MIN:-2e-6}
WARMUP=${WARMUP:-200}
FREEZE_EPOCHS=${FREEZE_EPOCHS:-5}
DROPOUT=${DROPOUT:-0.05}
VAL_EVERY=${VAL_EVERY:-5}
VAL_LIMIT=${VAL_LIMIT:-24}
VAL_K=${VAL_K:-16}
N_SAMPLES=${N_SAMPLES:-16}
STEPS=${STEPS:-25}
RECON=${RECON:-median}
CAL_MODE=${CAL_MODE:-distance}
SKIP_TRAIN=${SKIP_TRAIN:-0}
SKIP_ROLLOUT=${SKIP_ROLLOUT:-0}
MAX_GAP=${MAX_GAP:-0.125}   # longest unscanned run in the rollout, fraction of H (0 = off)

mkdir -p "$OUT"
exec < /dev/null
exec > >(tee -a "$OUT/run.log") 2>&1

echo "=== $(date)  host $(hostname)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

if [ "$SKIP_TRAIN" = "1" ]; then
    echo "=== 1/5 training skipped: using $OUT/best.pt"
else
    echo "=== 1/5 training  ($(date))"
    $PY -m hackathon.inpainting.train_sequence \
        --init "$INIT" --out "$OUT" --epochs "$EPOCHS" --samples "$SAMPLES" \
        --batch "$BATCH" --lr "$LR" --stem-lr "$STEM_LR" --lr-min "$LR_MIN" \
        --warmup "$WARMUP" --freeze-epochs "$FREEZE_EPOCHS" --dropout "$DROPOUT" \
        --val-every "$VAL_EVERY" --val-limit "$VAL_LIMIT" --val-k "$VAL_K" --aug
fi

echo "=== 2/5 calibration on val  ($(date))"
$PY -m hackathon.inpainting.predict_sequence \
    --ckpt "$OUT/best.pt" --manifest data/scarred/val/manifest.csv --split val \
    --out "$OUT/pred_val" --n-samples "$N_SAMPLES" --steps "$STEPS" --recon "$RECON" \
    --calibrate --calibration-mode "$CAL_MODE"

echo "=== 3/5 prediction on test  ($(date))"
$PY -m hackathon.inpainting.predict_sequence \
    --ckpt "$OUT/best.pt" --manifest data/scarred/test/manifest.csv --split test \
    --out "$OUT/pred_test" --n-samples "$N_SAMPLES" --steps "$STEPS" --recon "$RECON"

echo "=== 4/5 evaluation  ($(date))"
$PY evaluate.py --manifest data/scarred/test/manifest.csv \
    --recon "$OUT/pred_test/recon" --uncertainty "$OUT/pred_test/std"
$PY -m hackathon.inpainting.baselines --by-label "$OUT/pred_test/recon/evaluation.csv"

if [ "$SKIP_ROLLOUT" = "1" ]; then
    echo "=== 5/5 closed-loop rollout skipped"
else
    echo "=== 5/5 closed-loop rollout  ($(date))"
    $PY -m hackathon.inpainting.eval_sequence \
        --seq-ckpt "$OUT/best.pt" --single-ckpt "$INIT" \
        --keep 4,8,16 --n-samples 8 --steps 20 --max-gap "$MAX_GAP" --out "$EVAL_OUT"
fi

echo "=== done  ($(date))"
