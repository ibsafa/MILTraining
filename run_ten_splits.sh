#!/bin/bash
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: $0 FEATURE_DIR SLIDE_TABLE OUTPUT_DIR [GPU]"; exit 2; }
H5="$1"; TABLE="$2"; OUT="$3"; GPU="${4:-0}"
mkdir -p "$OUT"
for SEED in 442 443 444 445 446 447 448 449 450 451; do
    python train_with_synthetic_bags.py \
        --h5_directory "$H5" --master_df_path "$TABLE" --output_dir "$OUT/seed_$SEED" \
        --random_state "$SEED" --num_epochs 15 --batch_size 32 --learning_rate 0.0001 --weight_decay 0.01 \
        --val_split 0.15 --test_split 0.15 --dropout 0.4 --attention_dropout 0.15 --latent_dim 128 \
        --min_patches 50 --max_patches 10000 --stratification_bins 5 \
        --phase1_loss_type cross_entropy --phase2_loss_type cross_entropy \
        --enable_val_epoch_sampling --enable_full_slide_final_eval --gpu_device "$GPU" \
        > "$OUT/seed_$SEED.log" 2>&1
done
