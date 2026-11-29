"""Build the two s1K training sets from the six variants written by convert_s1k.py.

  <output>/s1k_2_thinkers/group_think_data.jsonl  (998 samples)
      every dual_thinker_full_trajectories sample, plus the dual_thinker_attempts_only samples
      whose question is not already covered
  <output>/s1k_1_thinker/group_think_data.jsonl   (1000 samples)
      single-thinker full trajectories (one of Gemini/DeepSeek per question, chosen at random),
      topped up to 1000 with a random sample of single-thinker attempts
"""
import argparse
import json
import os
import random
from collections import defaultdict


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(samples, path, ensure_ascii):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=ensure_ascii) + "\n")


def dual_thinker_set(full, attempts):
    names = {s["dataset_name"] for s in full}
    return full + [s for s in attempts if s["dataset_name"] not in names]


def pick_one_per_question(deepseek, gemini, seed=42):
    """One sample per question; when both models have one, pick at random."""
    random.seed(seed)
    by_name = defaultdict(list)
    for s in deepseek + gemini:
        by_name[s["dataset_name"]].append(s)
    return [group[0] if len(group) == 1 else random.choice(group) for group in by_name.values()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Output directory of convert_s1k.py.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-single", type=int, default=1000, help="Size of the single-thinker set.")
    args = ap.parse_args()
    v = lambda name: read_jsonl(os.path.join(args.input, f"{name}.jsonl"))

    dual = dual_thinker_set(v("dual_thinker_full_trajectories"), v("dual_thinker_attempts_only"))
    write_jsonl(dual, os.path.join(args.output, "s1k_2_thinkers", "group_think_data.jsonl"), ensure_ascii=True)

    full = pick_one_per_question(v("single_thinker_deepseek_with_glue"), v("single_thinker_gemini_with_glue"))
    attempts = pick_one_per_question(v("single_thinker_deepseek_attempt"), v("single_thinker_gemini_attempt"))
    random.seed(1)
    single = full + random.sample(attempts, args.num_single - len(full))
    write_jsonl(single, os.path.join(args.output, "s1k_1_thinker", "group_think_data.jsonl"), ensure_ascii=False)

    print(f"s1k_2_thinkers: {len(dual)} samples")
    print(f"s1k_1_thinker: {len(single)} samples ({len(full)} full trajectories)")


if __name__ == "__main__":
    main()
