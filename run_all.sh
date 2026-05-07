#!/bin/bash
# Run joint SCD training across 3 seeds × 3 datasets.
#
# Usage:
#   bash run_all.sh [gpu]
#
# Results: ./export/seed_<SEED>/<dataset>/scd_joint/

GPU=${1:-0}
SEEDS="1 42 3407"
DATASETS="mimic_mortality c12 mimic_decompensation mimic_phenotyping mimic_lengthofstay"

for SEED in $SEEDS; do
    for DATASET in $DATASETS; do
        echo ""
        echo "=== SEED=$SEED  DATASET=$DATASET ==="
        bash run.sh "$SEED" "$DATASET" "$GPU"
        if [ $? -ne 0 ]; then
            echo "ERROR: failed for seed=$SEED dataset=$DATASET. Aborting."
            exit 1
        fi
    done
done

echo ""
echo "All experiments complete."
echo "Results: ./export/seed_<SEED>/<dataset>/scd_joint/"
