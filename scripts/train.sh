# !/bin/bash
export TRACKIO_DIR="trackio/"

uv run scripts/train.py --dataset_path='split-data/' \
    --tokenizer=Qwen/Qwen3.5-35B-A3B \
    --checkpoint_dir='ckpt/' \
    --logfile_path='logs/test.log' \
    --wandb_project_name='Trainer Test m1pro' \
    --wandb_run_name='first run kinda excited' \
    --lr=0.0005 \
    --device='mps' \
    --num_epochs=4 \
    --batch_size=4 \
    --eval_every=40 \
    --save_every=200 \
    --grad_accumulation_steps=4 \