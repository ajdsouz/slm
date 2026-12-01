# Scaling-law estimates and GPU batch-size measurements

## What is ready

The loss calculation is reproduced below. A benchmark script for the team's actual SLM implementation is included. Seven local tests cover CPU execution, token accounting, saved tokenized data, CUDA device selection, and simulated OOM classification. CUDA measurements on A5000/A100 are still pending; CPU test results are not GPU performance estimates.

These utilities build on `integration/baseline` at commit `021534d9cd593b8bcb7692c1495c86f8546f6121`. They use the existing model and data loader.

## 1. Loss calculation

The function in nanoGPT's `scaling_laws.ipynb` reproduces the Chinchilla Approach 3 fit:

$$L(N,D)=1.69+406.4/N^{0.34}+410.7/D^{0.28}.$$

Use counts, not counts in millions: `N=20_000_000`, `D=100_000_000`. Loss is in natural-log units. These are fitted estimates, not measured validation results. Sources: [nanoGPT notebook](https://github.com/karpathy/nanoGPT/blob/master/scaling_laws.ipynb), blob SHA `946ea831dc721647126b76f20ed2d423a6a86106`; [Hoffmann et al., Appendix D.2 and F](https://arxiv.org/html/2203.15556v1).

| Literal N supplied to formula | Training tokens D | Formula output |
|---|---:|---:|
| 20,000,000 | 100,000,000 | 5.391786 |
| 30,000,000 | 100,000,000 | 5.219423 |

### Parameter-count convention matters

The course excludes embeddings from its model-size limit. Chinchilla Appendix F counts embedding matrices in its total. nanoGPT's sizing helpers also add a vocabulary output projection even where comments say input embeddings are excluded. We should therefore record both parameter counts, count tied weights once, and use the actual total when exploring this fit. A label such as “20M backbone” is insufficient to specify N.

The two provisional benchmark configurations retain the pilot's Qwen tokenizer and tied embedding/output weights. Parameter counts were verified by instantiating the actual model on PyTorch's meta device:

| Benchmark config | Layers / width / FFN | Excluding embeddings | Total including tied embeddings once | D | Formula using total N |
|---|---|---:|---:|---:|---:|
| `benchmark-20m.json` | 9 / 384 / 1408 | 19,924,224 | 115,185,792 | 100,000,000 | 4.791369 |
| `benchmark-30m.json` | 8 / 512 / 1792 | 30,429,696 | 157,445,120 | 100,000,000 | 4.716968 |

These are candidate configurations for testing, not an agreed team training recipe. Changing the tokenizer changes these totals and the meaning of per-token loss. Their different shapes are also separate architectures, not an isolated parameter-count ablation.

### Interpretation

The original paper describes training models on 5–500 billion tokens; our 100 million-token proposal is far below that range. Its corpus and tokenizer also differ from FineWeb-Edu and our Qwen tokenizer. The paper reports larger fit residuals at low compute. The notebook itself describes its reproduction as an approximate guide. Do not treat any value above as an acceptance threshold or a calibrated prediction for this project.

The existing pilot is a useful check on transfer: using its 71,906,816 total parameters and 4,096,000 training targets gives **8.338079** from the formula, whereas measured validation loss was **6.379319**. This mismatch is not evidence that the SLM beats a universal scaling law; the data, model and evaluation conditions differ. One pilot also cannot fit or validate a new scaling law.

Consequently, this calculation does **not** establish that a 20M/30M-backbone model trained on 100M tokens must obtain loss 2–4. A defensible project-specific forecast needs several completed runs with the same tokenizer, held-out data, context/evaluation method and suitable schedules. Compare actual held-out loss at matched token or compute budgets. Fit only after collecting enough independent completed runs, and test the fit on a held-out run. Do not use this one pilot's intermediate checkpoints as independent runs with their own fully decayed schedules.

Reproduce the literal calculation:

```bash
python scripts/estimate_scaling_loss.py --parameters 20000000 30000000 --tokens 100000000
```

For the provisional configurations:

```bash
python scripts/estimate_scaling_loss.py --parameters 115185792 157445120 --tokens 100000000
```

## 2. Batch-size measurements

The aim is the fastest stable **microbatch** for each GPU/context/configuration, while preserving the **effective token batch**. This measures hardware efficiency; it does not determine the best statistical batch size for convergence.

For one GPU:

`tokens_per_optimizer_step = microbatch × context_length × accumulation_steps`

For example, with 8,192 tokens/update and context 512, microbatch 4 uses 4 accumulation steps; microbatch 8 uses 2. The benchmark rejects or skips combinations that would silently change this token budget.

The initial grid uses contexts 256/512/1024 and microbatches 1/2/4/8/16/32, where compatible. The 8,192-token budget is a controlled comparison setting, not a recommended training batch. If the fastest result is at the grid boundary, test larger microbatches using a separately labelled, larger effective-token budget. Do not mix those results with the fixed-budget comparison or claim an untested maximum.

Run the same command on each **allocated GPU**, after activating the project environment. On a university cluster, run inside a scheduled GPU job, not on the login node. `CUDA_VISIBLE_DEVICES` should expose the allocated device. Do not use `torchrun`; this script benchmarks one GPU at a time.

First inspect the grid without running it:

```bash
uv run python scripts/benchmark_training.py \
  --config configs/benchmark-20m.json configs/benchmark-30m.json \
  --output-dir runs/benchmark-plan --list-only
```

Then measure. Use a new output directory for each GPU/run:

```bash
uv run python scripts/benchmark_training.py \
  --config configs/benchmark-20m.json configs/benchmark-30m.json \
  --contexts 256 512 1024 --microbatches 1 2 4 8 16 32 \
  --tokens-per-step 8192 --precision bf16 --device cuda \
  --warmup 3 --steps 10 --repeats 3 \
  --output-dir runs/benchmark-a100-40gb
```

The script records the detected GPU name, UUID, memory, PyTorch/CUDA version, FP32 matmul setting, model source hash, parameter counts and configuration. It warms up the optimizer, synchronizes CUDA around timing, and runs each case in a fresh process. OOM, timeout and other errors are reported without invented measurements. Results are saved incrementally.

Reported metrics include median tokens/s and step time, timing spread, peak PyTorch allocated/reserved memory, plus optional device-wide `nvidia-smi` utilization, power and memory samples. GPU utilization is not memory occupancy or model FLOP utilization (MFU). The sampler selects the CUDA device's UUID to respect scheduler device mapping. Unsupported or insufficient samples remain null. Use an otherwise idle GPU; MIG or shared allocations need separate interpretation. If rounds are too short/noisy, increase `--steps` and rerun.

By default the input tokens are synthetic and resident on the GPU. This isolates training compute; it excludes data loading, checkpoint writing and validation. Synthetic loss is only checked for finiteness, not interpreted as language-model quality. For an end-to-end loader comparison, add a saved, tokenized DatasetDict and the matching EOS ID:

```bash
uv run python scripts/benchmark_training.py \
  --config configs/benchmark-20m.json \
  --contexts 256 512 1024 --microbatches 2 4 8 \
  --tokens-per-step 8192 --precision bf16 --device cuda \
  --data-dir /path/to/saved-tokenized-dataset --split train --eos-token-id 248046 \
  --output-dir runs/benchmark-a100-40gb-data
```

The example EOS ID belongs to the pinned Qwen tokenizer. Use the actual prepared dataset and verify its tokenizer. This mode times the project's CPU packing and device transfers. Final partial batches are skipped/restarted to keep the benchmark batch fixed. It still excludes validation and checkpoint I/O; check the chosen candidates again in normal training. Do not feed unprocessed text to this option.

The benchmark preserves the current manual attention implementation, AdamW defaults, FP32 parameter storage and selected autocast precision. `torch.compile`, fused attention and optimizer changes are separate later experiments. It does not import nanoGPT's GPT-2 model or its hard-coded A100 FLOP denominator.

Outputs:

- `plan.json`: exact cases, including skipped combinations.
- `results.csv` / `results.json`: measured cases and status.
- `best_observed.json`: highest measured throughput per config/context in this grid, not a universal optimum.
- Per-case JSON/log files and optional `.gpu.csv` telemetry.

## 3. Current measurement status

| Hardware | Status |
|---|---|
| RTX A5000 24GB | Earlier pilot measured ~7.1k tokens/s, ~2.99 GiB peak allocation at context 256, microbatch 2, accumulation 4. Its rate includes periodic validation/checkpoint overhead. It is not a batch-size sweep. |
| A100 40GB | Not measured. Script ready for an allocated GPU. |
| A100 80GB | Not measured. Script ready for an allocated GPU. |

The calculation, benchmark configurations and local checks are ready. GPU tuning results require running the script on each target GPU.

## References

1. [nanoGPT scaling notebook](https://github.com/karpathy/nanoGPT/blob/master/scaling_laws.ipynb).
2. [Hoffmann et al. (2022), Sections 3.3, D.2, F](https://arxiv.org/html/2203.15556v1).
3. [nanoGPT bench.py](https://github.com/karpathy/nanoGPT/blob/master/bench.py), a reference for warmup and timed training steps.
4. [PyTorch CUDA timing and memory semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html).
5. [NVIDIA nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
6. [Tokenization and evaluation context affect per-token perplexity](https://huggingface.co/docs/transformers/en/perplexity).
7. [Course model-size requirements](https://ypdu.github.io/courses/building-language-models-from-scratch/).
