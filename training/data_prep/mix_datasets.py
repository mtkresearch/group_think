"""Mix several Group Think datasets into one curriculum.

The output has --epochs blocks of --samples-per-epoch samples. In block e the share of dataset i
moves from its initial to its final ratio:

    ratio_i(e) = (1 - a(e)) * initial_i + a(e) * final_i,   a(e) = 1 - exp(-rate * e / (E - 1))

(for --decay-type exponential; a = 1 in the last block). Each block is sampled from the inputs
(without replacement when the input is large enough), shuffled, tagged with its `epoch`, and
appended, so training without shuffling walks through the curriculum.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def interpolate_ratios(initial, final, epochs, decay_rate, decay_type):
    initial, final = np.array(initial), np.array(final)
    out = []
    for epoch in range(epochs):
        if epochs == 1:
            alpha = 0
        elif epoch == epochs - 1:
            alpha = 1.0
        elif decay_type == "linear":
            alpha = epoch / (epochs - 1)
        elif decay_type == "exponential":
            alpha = 1 - np.exp(-decay_rate * epoch / (epochs - 1))
        elif decay_type == "power":
            alpha = (epoch / (epochs - 1)) ** decay_rate
        elif decay_type == "sigmoid":
            alpha = 1 / (1 + np.exp(-(epoch / (epochs - 1) - 0.5) * decay_rate * 10))
        else:
            raise ValueError(f"Unknown decay type {decay_type}")
        out.append(((1 - alpha) * initial + alpha * final).tolist())
    return out


def sample_from(dataset, n, seed):
    random.seed(seed)
    if not dataset:
        return []
    if n >= len(dataset):
        return random.choices(dataset, k=n)
    return random.sample(dataset, n)


def mix_epoch(datasets, ratios, total, epoch, seed):
    s = sum(ratios)
    ratios = [r / s for r in ratios] if s > 0 else [1.0 / len(ratios)] * len(ratios)
    counts = [int(total * r) for r in ratios]
    # Rounding: give the remainder to the last non-empty dataset (or take the excess from the last
    # dataset that has enough).
    allocated = sum(counts)
    if allocated < total:
        for i in range(len(counts) - 1, -1, -1):
            if datasets[i]:
                counts[i] += total - allocated
                break
    elif allocated > total:
        for i in range(len(counts) - 1, -1, -1):
            if counts[i] >= allocated - total:
                counts[i] -= allocated - total
                break

    mixed = []
    for i, (dataset, n) in enumerate(zip(datasets, counts)):
        if n > 0 and dataset:
            mixed.extend(sample_from(dataset, n, seed + epoch * 1000 + i))
    random.seed(seed + epoch * 1000 + 999)
    random.shuffle(mixed)
    return mixed, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="Comma-separated group_think_data.jsonl files.")
    ap.add_argument("--initial-ratios", required=True)
    ap.add_argument("--final-ratios", required=True)
    ap.add_argument("--samples-per-epoch", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--decay-type", default="linear", choices=["linear", "exponential", "power", "sigmoid"])
    ap.add_argument("--decay-rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True, help="Output group_think_data.jsonl.")
    args = ap.parse_args()

    inputs = [p.strip() for p in args.inputs.split(",")]
    initial = [float(x) for x in args.initial_ratios.split(",")]
    final = [float(x) for x in args.final_ratios.split(",")]
    if not len(inputs) == len(initial) == len(final):
        ap.error("--inputs, --initial-ratios and --final-ratios must have the same length")
    datasets = [read_jsonl(p) for p in inputs]

    epoch_ratios = interpolate_ratios(initial, final, args.epochs, args.decay_rate, args.decay_type)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_epoch = []
    with open(out, "w", encoding="utf-8") as f:
        for epoch in range(args.epochs):
            mixed, counts = mix_epoch(datasets, epoch_ratios[epoch], args.samples_per_epoch, epoch, args.seed)
            for sample in mixed:
                sample["epoch"] = epoch + 1
                f.write(json.dumps(sample) + "\n")
            per_epoch.append({"epoch": epoch + 1, "samples_per_input": counts})
            print(f"epoch {epoch + 1}: {counts}")

    report = {"inputs": inputs, "input_sizes": [len(d) for d in datasets], **{
        k: getattr(args, k) for k in ["samples_per_epoch", "epochs", "decay_type", "decay_rate", "seed"]},
        "initial_ratios": initial, "final_ratios": final, "per_epoch": per_epoch}
    with open(out.parent / "mix_report.yaml", "w") as f:
        yaml.dump(report, f, sort_keys=False)


if __name__ == "__main__":
    main()
