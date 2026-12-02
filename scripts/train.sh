# !/bin/bash

export TRACKIO_DIR="trackio/"

uv run scripts/train.py --dataset_path='split-data/' \
    --tokenizer=Qwen/Qwen3.5-35B-A3B \
    --train-size=1.0 \
    --checkpoint_dir='ckpt/' \
    --log_dir='logs/' \
    --wandb_project_name='Trainer Test m1pro' \
    --wandb_group_name=baseline \
    --wandb_run_name='first run kinda excited' \
    --lr=0.0005 \
    --device='mps' \
    --num_epochs=4 \
    --batch_size=4 \
    --eval_every=40 \
    --save_every=200 \
    --grad_accumulation_steps=4 \