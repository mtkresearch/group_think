# Data generation for Group Think

This folder contains the pipeline that produced
[GroupThink_4k](https://huggingface.co/datasets/MediaTek-Research/GroupThink_4k). For each question
with a verifiable answer, `N` **thinkers** (instances of the same LLM) reason in parallel over
several rounds, and an **orchestrator** steers them:

1. **Truncation.** The orchestrator splits each trace into indexed chunks and drops low-value suffixes.
2. **Thinking-about-thinking (TaT) cues.** Each thinker gets a meta-behaviour cue (e.g. *follow*,
   *verify*, *integrate*, *delegate*). The thinker turns it into a private *inner voice*, which
   conditions its next public continuation.
3. **Judging.** An LLM judge scores correctness, collaborativeness and repetition. Samples below the
   thresholds are rejected.

In the paper the thinker is `Qwen3-30B-A3B` and the orchestrator/judge is `Llama-4-Scout-17B-16E`.

## Layout

| Path | Purpose |
|---|---|
| `run_fwo.py` | Entry point. Runs the few-words-orchestrator (FWO) algorithm asynchronously over the samples of a dataset |
| `fwo_algo.py` | The algorithm. `FewWordsOrcheConfig` holds its hyper-parameters; `FewWordsOrchestrator.run` is the main loop |
| `default_config.yaml` | Models, dataset, algorithm hyper-parameters and all prompts (base config of `generate_exp_config.py`) |
| `thinking_about_thinking_prompts.py` | The TaT cue library |
| `reward.py`, `bbeh_evaluator.py` | Rule-based answer checking and repetition scores |
| `generate_exp_config.py`, `scripts/prod_gen/` | Generate per-dataset configs, the launch script and the analysis script for production runs |
| `trace_visualizer_fwo.py` | Gradio viewer for generated sessions |
| `postprocess/` | Turn raw logs into Group Think training data. `build_groupthink_4k.sh` is the exact recipe for GroupThink_4k |
| `src/models/` | Model back-ends: `OR-qwen3-30b-a3b` and `OR-llama-4-scout` on OpenRouter, or a self-hosted SGLang server (`SGLang`) |
| `src/data/` | Seed-dataset loaders (MMLU-Pro, ExploreToM, BrainTeaser, BBEH, Big-Math) and the chat log |
| `tests/` | Unit tests for the workspace helpers in `fwo_algo.py` |

## Installation

```bash
conda create -n group_think_datagen python=3.12
conda activate group_think_datagen
pip install -r requirements.txt
export OPENROUTER_API_KEY=...
```

## Seed data

GroupThink_4k was seeded from MMLU-Pro, ExploreToM, BrainTeaser, BIG-Bench Extra Hard (BBEH) and
Big-Math-RL-Verified. Each source is loaded by a dataset class in `src/data/hf_dataset.py`, selected
by `data.name_or_path` in the config. With `data.use_load_from_disk: true`, the loader reads a local
copy saved with `datasets.save_to_disk` from `data.local_path`. Otherwise it loads `name_or_path`
from the Hugging Face Hub.

## Generate traces

Production runs go through a config folder: `generate_exp_config.py` writes one config per seed
dataset (from `default_config.yaml`) plus the launch and analysis scripts.

```bash
export OPENROUTER_API_KEY=...
python3 generate_exp_config.py --data_path /path/to/seed_data --datasets brainteaser
cd config_<date>_<time>_<commit>
./run.sh            # one run_fwo.py process per config; logs go to ./logs
./run_analysis.sh   # accuracy / judge scores per round and API cost -> ./analysis
```

`--data_path` is the folder that holds the seed datasets (`brainteaser/`, `mmlu_pro/`, `explore_tom/`,
`big_math/`, `bbeh/`, saved with `save_to_disk`). `--datasets` takes any of `brainteaser`, `mmlu_pro`,
`tom`, `big_math`, `bbeh_<task>`, or `all`. With the default config, each run uses 4 thinkers for 15
rounds on samples 0–19 of the dataset; change `few_words.num_thinkers` and `data.sample` in
`default_config.yaml` (or in the generated configs) for other settings. A single config can also be
run directly:

```bash
python3 run_fwo.py --config config_<...>/config_brainteaser.yaml --logdir logs
```

Each sample writes a folder under `logs/.../trace_log/<sample_id>/` with:

- `few_words_chat.jsonl`: the full message history of every model call.
- `few_words_summary.json`: the traces, inner voices, TaT cues, orchestrator decisions and judge
  scores for every round. Post-processing reads this file.

To inspect a run:

```bash
python3 trace_visualizer_fwo.py --log path/to/log_dir
```

## From raw logs to GroupThink_4k

```bash
python3 postprocess/run_convert_raw_data_to_gt_data.py path/to/logs path/to/output \
    --tokenizer Qwen/Qwen2.5-0.5B-Instruct --turn 14 --min-collab 1 --min-num-thinkers 2 \
    --n_toks_per_turn 32 --token-ratio 0.05
```

`postprocess/build_groupthink_4k.sh` chains the filtering for the 4-, 8- and 16-thinker runs, merges
them (`merge_gtd_datasets.py`), and keeps one sample per question (`filter_gtd_duplicates.py`, which
prefers 16-thinker samples). This gives the 4,050 samples of GroupThink_4k (1,508 / 2,048 / 494 with
4 / 8 / 16 thinkers).

## Tests

```bash
python -m pytest tests
```
