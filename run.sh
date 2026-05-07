#!/bin/bash
# Run joint SCD training on one dataset.
#
# Usage:
#   bash run.sh [seed] [dataset] [gpu]
#
#   bash run.sh 42  mimic_mortality 0
#   bash run.sh 42  c12             0
#   bash run.sh 42  mimic_decompensation 0

SEED=${1:-42}
DATASET=${2:-mimic_mortality}
GPU=${3:-0}

export CUDA_VISIBLE_DEVICES=$GPU
SAVE_DIR="./export/seed_${SEED}/"

echo "=== Joint SCD  seed=$SEED  dataset=$DATASET ==="
python main_joint_scd.py \
    --dataset        $DATASET \
    --epochs         50       \
    --lr             5e-4     \
    --d_model        32       \
    --e_layers       2        \
    --n_heads        4        \
    --batch_size     128      \
    --dropout        0.1      \
    --min_mask_ratio 0.0      \
    --max_mask_ratio 0.75     \
    --diff_steps     500      \
    --lambda_miss    0.01     \
    --lambda_diff    0.1      \
    --intent_weight  0.5      \
    --seed           $SEED    \
    --save_dir       $SAVE_DIR
