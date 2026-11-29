# Pilot: inference-only Group Think

These experiments show that existing instruct models already have some Group Think behaviour
when run with a modified inference scheme, without any training. Several thinkers decode in rounds
of `TOKENS_PER_ROUND` tokens. After each round, every thinker sees the other thinkers' progress in
its prompt and continues its own response.

Three completion tasks are included:

| Task | Script | Default model (paper) |
|---|---|---|
| Enumeration | `llmonk/generate-bloons/task_enum_refactored.py` | `Llama-3.1-8B-Instruct` |
| Divide & conquer (Floyd–Warshall) | `llmonk/generate-bloons/task_floyd_refactored.py` | `Llama-3.3-70B-Instruct` |
| Programming | `llmonk/generate-bloons/task_coding_refactored.py` | `Llama-3.1-8B-Instruct` |

## Setup

```bash
pip install -r requirements.txt   # also installs this folder as the `llmonk` package
```

## Run

A single run with `N` thinkers:

```bash
python3 llmonk/generate-bloons/task_floyd_refactored.py <run_id> <num_thinkers>
```

Override the model with `MODEL_NAME` (any Hugging Face causal LM with a chat template):

```bash
MODEL_NAME=unsloth/Llama-3.1-8B-Instruct python3 llmonk/generate-bloons/task_enum_refactored.py 1 4
```

`run_enum.sh`, `run_floyd.sh` and `run_coding.sh` sweep `num_thinkers = 1..10` and keep going with
higher run IDs until you stop them (Ctrl-C).

## Outputs

Results are written to
`results-bloons2/<task>/<model>/script_<task>/tokens_per_round<K>/p-<N>-attempt-<run_id>/<example_id>.yaml`.
Each file records the prompt, the thinkers' outputs, the number of tokens per thinker in each round,
and task-specific progress fields (for example, the registered `Edges[i][j]` entries per round for
Floyd–Warshall). The completion coverage reported in the paper is computed from these logs.

## Acknowledgement

The `llmonk` utilities are adapted from
[Large Language Monkeys](https://github.com/ScalingIntelligence/large_language_monkeys).
