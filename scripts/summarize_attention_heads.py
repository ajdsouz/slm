
"""Summarize controlled attention-head experiments."""

import csv
import json
from pathlib import Path


def main() -> None:
    root = Path("runs/attention-heads-smoke")

    # Fixed inference settings
    batch_size = 1
    prompt_length = 8
    max_new_tokens = 8

    head_counts = [4, 2, 1]

    # Load training results
    training_results = json.loads(
        (root / "comparison.json").read_text(
            encoding="utf-8"
        )
    )

    results = {}

    for heads in head_counts:

        # Find the corresponding training result
        training = next(
            result for result in training_results
            if result["n_heads"] == heads
        )

        # Load inference results
        report = json.loads(
            (root / f"inference-{heads}.json").read_text(
                encoding="utf-8"
            )
        )

        # Verify the model architecture
        assert report["model_config"]["n_heads"] == heads
        assert report["model_config"]["n_kv_heads"] == heads

        # Select the same inference settings
        inference = next(
            result for result in report["results"]
            if result["prefill"]["batch_size"] == batch_size
            and result["prefill"]["prompt_length"] == prompt_length
            and result["decoding"]["max_new_tokens"] == max_new_tokens
        )

        prefill = inference["prefill"]
        decoding = inference["decoding"]

        results[heads] = {
            "Head dimension": training["head_dim"],
            "Parameters": training["parameters"],
            "Non-embedding parameters":
                training["parameters_excluding_embeddings"],
            "Training steps": training["step"],
            "Training tokens": training["total_tokens"],
            "Validation tokens": training["validation_tokens"],
            "Validation loss": training["validation_loss"],
            "Perplexity": training["perplexity"],
            "Training throughput (tokens/s)":
                training["session_tokens_per_second"],
            "Prefill latency (ms)":
                prefill["prefill_latency_ms"],
            "Prefill throughput (tokens/s)":
                prefill["prefill_tokens_per_second"],
            "Decoding latency (ms/token)":
                decoding["decoding_latency_ms_per_token"],
            "Decoding throughput (tokens/s)":
                decoding["decoding_tokens_per_second"],
        }

    # Print a comparison table
    print(
        f"Batch size: {batch_size}, "
        f"Prompt length: {prompt_length}, "
        f"Max new tokens: {max_new_tokens}"
    )

    header = ["Metric", "4 heads", "2 heads", "1 head"]

    print("| " + " | ".join(header) + " |")
    print("|---|---:|---:|---:|")

    rows = []

    for metric in results[4]:
        values = []

        for heads in head_counts:
            value = results[heads][metric]

            if isinstance(value, float):
                value = round(value, 6)

            values.append(value)

        row = [metric, *values]
        rows.append(row)

        print("| " + " | ".join(map(str, row)) + " |")

    # Save the comparison as CSV
    output_path = root / "attention_heads_summary.csv"

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\nSummary saved to {output_path}")


if __name__ == "__main__":
    main()
