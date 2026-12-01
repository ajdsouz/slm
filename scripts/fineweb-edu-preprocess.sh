#!/bin/bash

export HF_HOME="/scratch/ajdsouza/hf/"

uv run scripts/preprocess-data.py \
    --dataset-name HuggingFaceFW/fineweb-edu \
    --subset sample-10BT \
    --num-proc 16 \
    --input-column text \
    --test-ratio 0.001 \
    --tokenizer Qwen/Qwen3.5-35B-A3B \
    --data-dir /local/ajdsouza/fineweb-10BT 
