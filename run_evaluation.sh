#!/bin/bash
# Evaluates the results of run_experiment.sh.
# Add --save_error_map to also save error-map figures to <dir_path>/eval_images/error_maps/.

cd "$(dirname "$0")"

python src/run_evaluation.py \
    --dir_path result/FoD500_0100samples_01 \
    --dataset_type FoD500 \
    --ignore_out_of_range \
    --calc_metrics

python src/run_evaluation.py \
    --dir_path result/DDFF-12_0200samples_01 \
    --dataset_type DDFF-12 \
    --ignore_out_of_range \
    --calc_metrics
