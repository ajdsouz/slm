# SLM - Small Language Model

This codebase contains code for pretraining and posttraining a Language Model for the software project [Building Language Models from Scratch](https://ypdu.github.io/courses/building-language-models-from-scratch/) instructed by Dr. Yupei Du.

## Installation

To install locally, use 

```bash
uv sync
```
This will install the the package along with the dev dependencies. The repo needs packages like `jaxtyping`, `beartype` and `pytest` to run static and runtime typechecking and coverage of tests.

### Development & Testing

A good way to contribute to this repo is by following the TDD (**Test Driven Development**) philosophy- for each feature that you would like to add, plan and write a comprehensive test for its behaviour, output (shapes, etc). Keep in mind that each component must be well documented (look at PEP257). An important component of documentation is to add typehints (PEP 484). We go a step further by using `jaxtyping` to also mention shapes of tensors that are received as input / returned by functions (look at attention in `src/slm/functional.py`). The repo uses the Google styleguide / docstring format. A very easy way to easily get a template for each function / class is to use the vscode extension `autoDocstring` by Nils Werner. 

To run tests (and do a health check of the repo at a particular point), run 

```bash
uv run pytest
```



## Preparing Dataset

The preprocessing scripts save tokenized Hugging Face datasets. Use the same
tokenizer for preprocessing and training; the current FineWeb scripts use
`Qwen/Qwen3.5-35B-A3B`. Create train/held-out splits before training:

```bash
uv run python scripts/make_splits.py \
  --path-to-dataset /path/to/tokenized-data \
  --test-ratio 0.001 \
  --save-path /path/to/tokenized-data-split
```

The loader reads the saved `input_ids` column from disk. It packs documents in
their stored order, appends EOS if missing, and allows attention across document
boundaries within a window. Inputs and next-token labels are shifted once in
the loader. The last short window is padded with targets set to `-100`.
Train and held-out splits are packed separately. This initial loader uses one
process (`num_workers=0`) and no shuffling so its exact cursor can be restored.

## Launching Pretraining

Run the complete pipeline locally with a small synthetic dataset:

```bash
uv run python -m slm.train --smoke-test --output-dir runs/smoke
```

For a first 100-step run on one allocated cluster GPU:

```bash
uv run python -m slm.train \
  --config configs/baseline-small.json \
  --data-dir /scratch/blmfs_2627_group2/data/fineweb-edu-10BT-split \
  --output-dir runs/fineweb-first-run
```

Confirm the tokenizer in the configuration matches the one used to create that
dataset. Token IDs alone cannot establish tokenizer identity. Vocabulary size,
EOS and padding IDs are read from this tokenizer; pretrained model weights are
not loaded. The example uses an 8-layer, 256-wide model with MHA, context 256,
and FP32. It is an initial run configuration for review, not a finalized
pretraining budget. Run training on an allocated compute node, not a login node.

The trainer uses AdamW, warmup and cosine decay, token-weighted gradient
accumulation, gradient clipping, periodic validation and atomic checkpoints.
CUDA `bf16` and `fp16` can be selected in the configuration; `fp16` uses gradient
scaling. This entry point supports one CPU or CUDA GPU, not distributed training.

Outputs are `config.json`, `metrics.jsonl`, `summary.json` and `latest.pt`.
Logs include token loss, learning rate, gradient norm and processed tokens.
The summary adds wall-clock throughput (including validation/checkpoint time)
and peak allocated CUDA memory. Checkpoints include Adam/scaler states, random
states and the document/token cursor. Resume with the original configuration:

```bash
uv run python -m slm.train \
  --config configs/baseline-small.json \
  --data-dir /scratch/blmfs_2627_group2/data/fineweb-edu-10BT-split \
  --output-dir runs/fineweb-first-run \
  --resume runs/fineweb-first-run/latest.pt
```

`--stop-after N` pauses at optimizer step N while keeping the original schedule.
Use a new output directory for a new experiment. Keep the saved dataset unchanged
when resuming. `max_steps` counts optimizer updates; the effective batch size is
`batch_size * gradient_accumulation_steps` windows, except at dataset boundaries.

## Evaluations

Training calls `slm.evaluation.evaluate` before the first update and at
`eval_every` intervals. It reports token-averaged held-out loss and perplexity on
the same prefix of at most `eval_batches` batches. These are monitoring metrics
for that prefix, not scores on the entire held-out corpus. For full evaluation,
pass the complete held-out loader to `evaluate`.

The CPU smoke test verifies the training path using synthetic repeating tokens.
Real-data GPU training, CUDA mixed precision and model quality must be validated
on the cluster separately.

## Warmup-Stable-Decay Learning Rate Schedule

The trainer supports both the original cosine schedule and a configurable Warmup-Stable-Decay (WSD) schedule.

The following training configuration fields control the learning rate schedule:

- `lr_schedule`: `"cosine"` (default) or `"wsd"`.
- `learning_rate`: Peak learning rate.
- `warmup_steps`: Number of linear warmup updates.
- `decay_start_step`: Number of completed optimizer updates before decay begins. For WSD, `null` keeps the learning rate constant after warmup.
- `min_lr_ratio`: Final learning rate as a fraction of the peak learning rate.
- `max_steps`: Total optimizer-step budget.

WSD uses linear warmup, a constant learning rate during the stable phase, and cosine decay to the specified minimum learning rate.

Stable WSD checkpoints can be reused for data scaling experiments. The `--branch-decay` flag allows a decay run to resume from a stable checkpoint in a separate output directory. Only the total training budget and decay start step may change when creating a decay branch.

The original cosine schedule remains the default for backward compatibility.

## Posttraining

```bash

```
