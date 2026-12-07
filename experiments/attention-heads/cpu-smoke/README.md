
# Preliminary Attention Head Ablation Study

## Experimental Setup

- Base branch: integration/baseline
- Device: local CPU
- Precision: FP32
- CPU threads: 1
- Random seed: 42
- Dataset: synthetic repeated tokens
- Vocabulary size: 16
- Model dimension: 32
- FFN dimension: 64
- Number of layers: 2
- Block size: 16
- Training batch size: 4
- Gradient accumulation steps: 2
- Learning rate: 0.01
- Training steps: 60
- Training tokens: 7,449
- Validation tokens: 167
- Dropout: 0.1
- Total parameters: 21,344

The number of query and KV heads was changed together
to maintain standard multi-head attention.

Inference settings:
- Batch size: 1
- Prompt length: 8
- Max new tokens: 8
- Warm-up iterations: 10
- Measured repetitions: 50
- KV cache: disabled

## Results

| Metric | 4 heads | 2 heads | 1 head |
|---|---:|---:|---:|
| Head dimension | 8 | 16 | 32 |
| Parameters | 21344 | 21344 | 21344 |
| Validation loss | 0.141593 | 0.136592 | 0.141118 |
| Perplexity | 1.152108 | 1.146361 | 1.151560 |
| Training throughput (tokens/s) | 2333.63 | 2570.25 | 3751.96 |
| Prefill latency (ms) | 3.3669 | 2.3882 | 2.2522 |
| Prefill throughput (tokens/s) | 2376.07 | 3349.80 | 3552.08 |
| Decoding latency (ms/token) | 3.1840 | 2.6919 | 5.1181 |
| Decoding throughput (tokens/s) | 314.07 | 371.48 | 195.38 |

## Preliminary Findings

- Reducing the number of heads improved training
  throughput and prefill efficiency in this experiment.
- The 2-head model achieved the lowest validation loss
  and highest decoding throughput.
- The 1-head model achieved the highest training
  throughput but the lowest decoding throughput.
- The parameter count remained unchanged across
  all three architectures.

## Limitations

- Tiny model and synthetic dataset.
- CPU-only experiments.
- Single random seed and one benchmark session per model.
- Performance measurements may be affected by CPU noise.
- Results may not generalize to larger models, real
  language data or GPU workloads.

## Next Steps

- Verify the observed decoding performance differences.
- Conduct controlled GPU experiments on real training data.
- Compare model quality, training throughput, inference
  efficiency and peak CUDA memory under identical settings.
