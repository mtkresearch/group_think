"""Turn s1K-1.1 into single- and dual-thinker Group Think samples.

Each s1K-1.1 question has a Gemini and a DeepSeek-R1 solution (thinking trajectory + attempt).
Six variants are written to <output>/<name>.jsonl:

  dual_thinker_attempts_only       2 thinkers: the two attempts (random order)
  single_thinker_gemini_attempt    1 thinker:  Gemini attempt
  single_thinker_deepseek_attempt  1 thinker:  DeepSeek attempt
  dual_thinker_full_trajectories   2 thinkers: trajectory + attempt of each model (random order)
  single_thinker_gemini_with_glue  1 thinker:  Gemini trajectory + glue sentence + attempt
  single_thinker_deepseek_with_glue 1 thinker: DeepSeek trajectory + glue sentence + attempt

Samples whose thinker path (system prompt + question + trace) exceeds --max-tokens-per-path tokens
are dropped, and each file is sorted by its longest thinker path.

The variants share one random stream seeded once with 42, so they must be built together, in
this order, to reproduce the released training data.
"""
import argparse
import json
import os
import random
from typing import Any, Dict, List

from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer

GLUE_PROMPTS = [
    "Based on my analysis above, here is my solution:",
    "Following my reasoning, the answer is:",
    "From my thinking process, I conclude that:",
    "Based on the above analysis, my solution is:",
    "After careful consideration, here's my answer:",
    "Following my step-by-step reasoning:",
    "Based on my detailed analysis:",
    "From my systematic approach:",
    "After working through the problem:",
    "Based on my reasoning above:",
]

# (type id, output name)
VARIANTS = [
    (1, "dual_thinker_attempts_only"),
    (2, "single_thinker_gemini_attempt"),
    (3, "single_thinker_deepseek_attempt"),
    (4, "dual_thinker_full_trajectories"),
    (5, "single_thinker_gemini_with_glue"),
    (6, "single_thinker_deepseek_with_glue"),
]

# Only used to estimate the length of a thinker path.
LENGTH_SYSTEM_PROMPT = ("You are a helpful AI assistant participating in a group thinking session. "
                        "Please provide your reasoning and solution to the given problem.")


def format_sample(item: Dict[str, Any], variant: int, glue_prompt: str, index: int) -> Dict[str, Any]:
    # thinker 0 = Gemini, thinker 1 = DeepSeek; swapped at random for the dual-thinker variants.
    t0 = (item.get("gemini_thinking_trajectory", ""), item.get("gemini_attempt", ""),
          item.get("gemini_grade", "Unknown"), item.get("gemini_grade_reason", ""))
    t1 = (item.get("deepseek_thinking_trajectory", ""), item.get("deepseek_attempt", ""),
          item.get("deepseek_grade", "Unknown"), item.get("deepseek_grade_reason", ""))
    if variant in (1, 4) and random.random() < 0.5:
        t0, t1 = t1, t0

    if variant == 1:
        traces = {"0": t0[1], "1": t1[1]}
    elif variant == 2:
        traces = {"0": t0[1]}
    elif variant == 3:
        traces = {"0": t1[1]}
    elif variant == 4:
        traces = {"0": f"{t0[0]}\n{t0[1]}", "1": f"{t1[0]}\n{t1[1]}"}
    elif variant == 5:
        traces = {"0": f"{t0[0]}\n{glue_prompt}\n{t0[1]}"}
    else:
        traces = {"0": f"{t1[0]}\n{glue_prompt}\n{t1[1]}"}

    if variant in (1, 4):
        evaluations = {"0": {"grade": t0[2], "reason": t0[3]}, "1": {"grade": t1[2], "reason": t1[3]}}
    elif variant in (3, 6):
        evaluations = {"0": {"grade": t1[2], "reason": t1[3]}}
    else:
        evaluations = {"0": {"grade": t0[2], "reason": t0[3]}}

    return {
        "dataset_name": f"s1k_{index}",
        "question": item["question"],
        "answer": item["solution"],
        "group_traces": traces,
        "evaluations": evaluations,
    }


def filter_and_sort(samples: List[Dict[str, Any]], tokenizer, max_tokens_per_path: int):
    n_tokens = lambda s: len(tokenizer.encode(s, add_special_tokens=True))
    system_tokens = n_tokens(LENGTH_SYSTEM_PROMPT)
    kept = []
    for sample in samples:
        prefix = system_tokens + n_tokens(sample["question"])
        lengths = [prefix + n_tokens(t) for t in sample["group_traces"].values()]
        if max(lengths) <= max_tokens_per_path:
            kept.append((max(lengths), sample))
    kept.sort(key=lambda x: x[0])  # stable
    return [s for _, s in kept]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="simplescaling/s1K-1.1",
                    help="HF dataset id, or a local copy saved with save_to_disk.")
    ap.add_argument("--output", required=True, help="Output directory.")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct", help="Tokenizer used for length filtering.")
    ap.add_argument("--max-tokens-per-path", type=int, default=2800)
    args = ap.parse_args()

    random.seed(42)
    if os.path.isdir(args.input):
        dataset = load_from_disk(args.input)["train"]
    else:
        dataset = load_dataset(args.input, split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    os.makedirs(args.output, exist_ok=True)

    for variant, name in VARIANTS:
        samples = []
        for idx, item in enumerate(dataset):
            glue_prompt = random.choice(GLUE_PROMPTS) if variant in (5, 6) else None
            samples.append(format_sample(item, variant, glue_prompt, idx))
        samples = filter_and_sort(samples, tokenizer, args.max_tokens_per_path)
        with open(os.path.join(args.output, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"{name}: {len(samples)} samples")


if __name__ == "__main__":
    main()
