# Group Think training, inference and evaluation

```
data_prep/   Builds the SFT mix from s1K-1.1 and GroupThink_4k
train/       SFT with the Group Think attention mask and position ids (Qwen2.5-32B, Llama-3.3-70B)
inference/   Group Think decoding with a shared KV cache, and the benchmark runner (incl. baselines)
evaluate/    Rule-based scores + LLM judge (collaborativeness, repetition, answer match) and aggregation
```

```bash
pip install -r requirements.txt   # plus a CUDA build of torch
```

## Format

A training sample is one sequence:

```
<chat template: system + user, generation prompt><Parallel><Path>
Thinker 1:
...</Path><Path>
Thinker 2:
...</Path>...</Parallel>
```

`<Parallel>`, `</Parallel>`, `<Path>`, `</Path>` are added as new tokens for Qwen2.5 and mapped onto
reserved tokens for Llama-3.3; their embeddings are initialised from the embeddings of the tag words.

- **Attention mask** (`train/utils.py: generate_groupthink_attention_mask`): causal, and a token at
  offset *t* inside thinker *a* also sees the tokens at offsets *< t* of every other thinker. This
  matches decoding, where all thinkers advance one token per step.
- **Position ids** (`generate_groupthink_textinfilling_position_ids`): thinker 1 continues after the
  prompt; thinker *k* (k > 1) starts at `(k-1) * 3000`.
- **Loss**: on the whole sequence (prompt included).
- Samples are consumed in order (no shuffling) so the curriculum of the training mix is preserved.

## Training data

The paper's training sets are in the dataset repo under `sft/`:

```bash
huggingface-cli download MediaTek-Research/GroupThink_4k --repo-type dataset --local-dir GroupThink_4k
# GroupThink_4k/sft/qwen2.5   text column gt_flatten_Qwen2.5-0.5B-Instruct_thinker_id
# GroupThink_4k/sft/llama3.3  text column gt_flatten_Llama-3.3-70B-Instruct_thinker_id
```

Both hold the same 20,000 samples in the same order: a curriculum of 20 blocks of 1,000 samples
mixed from s1K-1.1 with one thinker, s1K-1.1 with two thinkers, and GroupThink_4k. The shares go
from 0.9 / 0.1 / 0 to 0 / 0.3 / 0.7 on an exponential schedule. The two sets differ only in the chat
template of the text. To rebuild them:

```bash
GROUPTHINK_4K=GroupThink_4k/data/train.jsonl bash data_prep/build_training_data.sh
TOKENIZER=meta-llama/Llama-3.3-70B-Instruct GROUPTHINK_4K=GroupThink_4k/data/train.jsonl bash data_prep/build_training_data.sh
```

| Step | Script |
|---|---|
| s1K-1.1 → 6 single/dual-thinker variants, length filter 2,800 tokens per thinker | `data_prep/convert_s1k.py` |
| → `s1k_1_thinker` (1,000) and `s1k_2_thinkers` (998) | `data_prep/build_s1k_sets.py` |
| curriculum mix | `data_prep/mix_datasets.py` |
| flatten with the chat template → HF dataset | `data_prep/convert_to_hf.py` |

## Train

The trainer reads a HF dataset saved with `save_to_disk` that has a text column
`gt_flatten_Qwen2.5-0.5B-Instruct_thinker_id` (Qwen) or `gt_flatten_Llama-3.3-70B-Instruct_thinker_id`
(Llama) in the format above; override the column with `--text_field`.

```bash
TRAIN_DATA=GroupThink_4k/sft/qwen2.5  bash train/train_qwen2.5_32b.sh
TRAIN_DATA=GroupThink_4k/sft/llama3.3 bash train/train_llama3.3_70b.sh
```

Both scripts use one node with 8 GPUs (FSDP full shard, CPU-RAM-efficient loading), 1 epoch,
lr 5e-6 with cosine decay to 1e-8, 5% warmup, sequence length 16384.

## Inference

`inference/inference_text_infilling.py: group_think_cross_attend_generate_v2` is the decoder used for
all results in the paper. Every thinker keeps its own KV cache; at each step the caches are
concatenated into one memory `prompt || thinker 1 || ... || thinker N`, and all thinkers decode one
token (greedy) attending to that memory. Generation for a thinker stops at `</Path>` or after
`max_path_tokens` tokens.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from inference_text_infilling import group_think_cross_attend_generate_v2

model = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype="bfloat16", device_map="auto")
tok = AutoTokenizer.from_pretrained(ckpt)
paths = group_think_cross_attend_generate_v2(model, tok, "How many primes are below 30?",
                                             num_paths=4, max_path_tokens=512, verbose=False)
for p in paths:
    print(tok.decode(p.ids[0], skip_special_tokens=True))
```

### Benchmarks

`DATA_DIR` must contain one dataset per benchmark (saved with `save_to_disk`, or JSON/JSONL), named
`brainteaser`, `explore_tom`, `mmlu_pro`, `math500`, `gpqa_diamond`. The first 200 examples are used
(500 for MATH-500, all for GPQA-Diamond).

| Name | Fields read |
|---|---|
| `brainteaser` | `question.stem`, `question.choices[].{label,text}`, `answerKey` |
| `explore_tom` | `question`, `infilled_story`, `expected_answer` (test split of `facebook/ExploreToM`) |
| `mmlu_pro` | `question`, `options`, `answer_index` (`TIGER-Lab/MMLU-Pro`) |
| `math500` | `problem`, `answer` (`HuggingFaceH4/MATH-500`) |
| `gpqa_diamond` | `question`, `choices`, `answer` |

```bash
# Group Think model, 2/4/6/8/12/16 thinkers, 512 tokens per thinker
MODEL=ckpts/gt_qwen DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
# Baselines on the base model
MODEL=Qwen/Qwen2.5-32B-Instruct MODE=base         DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
MODEL=Qwen/Qwen2.5-32B-Instruct MODE=cot          DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
MODEL=Qwen/Qwen2.5-32B-Instruct MODE=parallel     DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
MODEL=Qwen/Qwen2.5-32B-Instruct MODE=parallel_cot DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
```

Outputs go to `eval_runs/<model>/<mode>_<n>/eval_outputs_<timestamp>/<dataset>_group_think_eval.jsonl`,
one line per question with the per-thinker traces in `group_traces`.

## Evaluate

The judge is `meta-llama/llama-4-scout` on [OpenRouter](https://openrouter.ai) (temperature 0.7).
It reads each thinker's trace and scores answer match with the gold answer, collaborativeness and
repetition. Rule-based correctness and n-gram repetition are computed as well.

```bash
export OPENROUTER_API_KEY=...
bash evaluate/run_evaluation.sh eval_runs/        # -> eval_score_*/..._evaluated.jsonl
bash evaluate/extract_all_scores.sh eval_runs/    # -> *.scores.json and eval_runs/metrics_table.csv
```

For each question, scores are reduced over thinkers (avg / max / min / median) and then averaged
over questions. The table reports `judge_score_max_avg` (judge gold score), `collaborative_max_avg`
(collaborativeness) and `repetition_max_avg`. Set `SKIP_JUDGE=true` to compute only the rule-based
metrics.

## Acknowledgements

The training code builds on [Multiverse](https://github.com/Multiverse4FM/Multiverse) and
[s1](https://github.com/simplescaling/s1). `evaluate/reward.py` is adapted from
[open-r1](https://github.com/huggingface/open-r1) and `evaluate/bbeh_evaluator.py` is from
[BIG-Bench Extra Hard](https://github.com/google-deepmind/bbeh) (Apache 2.0).
