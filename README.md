# Group Think: Collaborative Parallel Reasoning Model

Code and data for **Group Think**, where several reasoning threads ("thinkers") of one LLM are
generated concurrently and adapt to each other at the token level.

- **Paper:** *Group Think: Collaborative Parallel Reasoning Model*, NeurIPS 2026 Workshop on
  On-Device Intelligence. An earlier version of the paradigm is described in
  [arXiv:2505.11107](https://arxiv.org/abs/2505.11107).
- **Dataset:** [`MediaTek-Research/GroupThink_4k`](https://huggingface.co/datasets/MediaTek-Research/GroupThink_4k)

## Repository layout

| Directory | What it contains | Paper section |
|---|---|---|
| [`pilot/`](pilot) | Inference-only Group Think with off-the-shelf instruct models on enumeration, divide-and-conquer (Floyd–Warshall) and programming tasks | Latency and communication experiments (Sec. 5) |
| [`datagen/`](datagen) | The orchestrator / thinker / judge pipeline that generates collaborative traces, plus the filtering scripts that produced GroupThink_4k | Dataset design (Sec. 3) |
| [`training/`](training) | Group Think SFT, parallel inference with a shared KV cache, benchmark runner with baselines, and LLM-judge evaluation | Training and inference (Sec. 4), evaluation (Sec. 5) |

## Workflow

```
datagen/run_fwo.py ──► raw traces ──► datagen/postprocess/build_groupthink_4k.sh ──► GroupThink_4k

GroupThink_4k + s1K-1.1 ──► training/data_prep/build_training_data.sh ──► SFT mix (GroupThink_4k/sft/)
    ──► training/train/train_*.sh ──► Group Think model
    ──► training/inference/run_eval_benchmarks.sh ──► training/evaluate/run_evaluation.sh
    ──► training/evaluate/extract_all_scores.sh  (judge score, collaborativeness, repetition)
```

You can skip data generation and download the released dataset, which also contains the SFT mix
used for training (`sft/qwen2.5`, `sft/llama3.3`):

```bash
huggingface-cli download MediaTek-Research/GroupThink_4k --repo-type dataset --local-dir GroupThink_4k
```

Each directory has its own README and `requirements.txt`; we recommend one environment per directory.

## Credentials

Data generation and the LLM judge in `training/evaluate` call models through
[OpenRouter](https://openrouter.ai). Set your key in the environment:

```bash
export OPENROUTER_API_KEY=...
```

Do not commit API keys. `api_config.json` is git-ignored; use `api_config.example.json` as a template
if you prefer a file.

## Acknowledgements

The training code builds on [Multiverse](https://github.com/Multiverse4FM/Multiverse) and
[s1](https://github.com/simplescaling/s1). The pilot experiments build on
[Large Language Monkeys](https://github.com/ScalingIntelligence/large_language_monkeys).

## Citation

```bibtex
@inproceedings{liao2026groupthink,
  title     = {Group Think: Collaborative Parallel Reasoning Model},
  author    = {Liao, Feng-Ting and Buffelli, Davide and Hsu, Chan-Jan and McGowan, Jamie and
               Vakili, Sattar and Chen, Yi-Chang and Wu, Yi-Wa and Hsu, Wen-Tse and Shiu, Da-shan},
  booktitle = {NeurIPS 2026 Workshop on On-Device Intelligence: Foundation Models under Real-World Constraints},
  year      = {2026}
}

@misc{hsu2025groupthink,
  title         = {Group Think: Multiple Concurrent Reasoning Agents Collaborating at Token Level Granularity},
  author        = {Hsu, Chan-Jan and Buffelli, Davide and McGowan, Jamie and Liao, Feng-Ting and
                   Chen, Yi-Chang and Vakili, Sattar and Shiu, Da-shan},
  year          = {2025},
  eprint        = {2505.11107},
  archivePrefix = {arXiv}
}
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). The GroupThink_4k dataset is derived from third-party
datasets and model outputs; see the dataset card for details.
