"""Flatten Group Think samples into the training text and save a HF dataset.

For every sample the column `gt_flatten_<tokenizer name>_thinker_id` holds

    <chat template: system + user, generation prompt><Parallel><Path>
    Thinker 1:
    ...
    </Path><Path>
    Thinker 2:
    ...
    </Path></Parallel>

where <tokenizer name> is the last component of --tokenizer (e.g. Qwen2.5-0.5B-Instruct), which is
the column train/sft_text_infilling.py reads by default. Sample order is preserved; the dataset has
a `train` split and an empty `validation` split.
"""
import argparse
import json
import os

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

SYSTEM_PROMPT = ("You are participating in a group think session where multiple thinkers are answering "
                 "the question in parallel resulting in concurrent thinking paths.")


def flatten(sample, tokenizer) -> str:
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sample["question"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    text += "<Parallel>"
    traces = sample["group_traces"]
    for thinker_id in sorted(traces, key=int):
        text += f"<Path>\nThinker {int(thinker_id) + 1}:\n{traces[thinker_id]}\n</Path>"
    return text + "</Parallel>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="group_think_data.jsonl")
    ap.add_argument("output", help="Directory for the HF dataset (save_to_disk).")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="Tokenizer whose chat template is applied, e.g. Qwen/Qwen2.5-0.5B-Instruct "
                         "or meta-llama/Llama-3.3-70B-Instruct.")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    field = f"gt_flatten_{os.path.basename(args.tokenizer.rstrip('/'))}_thinker_id"

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            rows.append({
                "question": s["question"],
                "answer": s["answer"],
                "group_traces": s["group_traces"],
                "evaluations": s["evaluations"],
                "epoch": s.get("epoch", "unknown"),
                field: flatten(s, tokenizer),
            })

    train = Dataset.from_list(rows)
    DatasetDict({"train": train, "validation": train.select([])}).save_to_disk(args.output)
    print(f"Saved {len(train)} samples to {args.output} (text column: {field})")


if __name__ == "__main__":
    main()
