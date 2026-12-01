"""Evaluate nanoGPT's Chinchilla fit; these are extrapolations, not measured losses."""

import argparse
import csv
import math
from pathlib import Path


def estimate_loss(parameters: float, tokens: float) -> dict[str, float]:
    """Use raw parameter/token counts, with natural-log cross-entropy units.

    Constants: nanoGPT scaling_laws.ipynb and Hoffmann et al., Appendix D.2.
    The paper counts embedding parameters. Transfer to our tokenizer/corpus
    and our small-data regime has not been calibrated.
    """
    if not all(math.isfinite(x) and x > 0 for x in (parameters, tokens)):
        raise ValueError("Parameter and token counts must be finite and positive")
    model_term = 406.4 / parameters**0.34
    data_term = 410.7 / tokens**0.28
    return {
        "parameters": parameters, "training_tokens": tokens,
        "constant_term": 1.69, "model_term": model_term, "data_term": data_term,
        "formula_loss_not_measurement": 1.69 + model_term + data_term,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", nargs="+", type=float, required=True)
    parser.add_argument("--tokens", nargs="+", type=float, required=True)
    parser.add_argument("--output", type=Path, help="New CSV file; existing files are not replaced")
    args = parser.parse_args()
    rows = [estimate_loss(n, d) for n in args.parameters for d in args.tokens]
    print("Uncalibrated formula outputs; N includes embeddings. Not acceptance thresholds.")
    for row in rows:
        print(f"N={row['parameters']:,.0f}, D={row['training_tokens']:,.0f}: "
              f"L={row['formula_loss_not_measurement']:.6f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
