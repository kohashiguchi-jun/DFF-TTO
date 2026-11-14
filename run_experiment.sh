#!/bin/bash
# Runs DFF-TTO on all FoD500 test samples (100 samples) and all DDFF-12 validation samples (200 samples).
# Results are written to result/<dataset>_<N>samples_<run id>/.
# To use multiple GPUs, list them, e.g. `--gpus 0 1 2 3` (the samples are split across the GPUs).

cd "$(dirname "$0")"

pairs=(
    FoD500 100
    DDFF-12 200
)

for ((i=0; i<${#pairs[@]}; i+=2)); do
    data=${pairs[i]}
    size=${pairs[i+1]}

    python src/run_experiment.py \
        --toTerminal \
        --toFile \
        --gpus 0 \
        --dataset_type $data \
        --preprocess cut \
        --sample_size $size \
        --mask_type dfv_uncertainty \
        --mask_threshold 0.0 \
        --scale_method charbonnier \
        --use_softmax \
        --main_loss_type charbonnier \
        --use_mask_in_loss \
        --learnable_part encoder \
        --learnable_range 0 23 \
        --num_itr 100 \
        --warmup_steps 5 \
        --base_lr 1e-7
done
