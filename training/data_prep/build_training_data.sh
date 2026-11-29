#!/usr/bin/env bash
# Build the SFT training set used in the paper (20,000 samples, a 20-block curriculum).
#
#   s1K-1.1 ──convert_s1k.py──► 6 variants ──build_s1k_sets.py──► s1k_1_thinker (1000), s1k_2_thinkers (998)
#   GroupThink_4k (4050 samples with 4/8/16 thinkers)
#   ──mix_datasets.py──► mixed/group_think_data.jsonl ──convert_to_hf.py──► mixed/hf_dataset_<tokenizer>
#
# Mixing ratios (s1k_1_thinker, s1k_2_thinkers, GroupThink_4k) move from 0.9/0.1/0 in the first
# block to 0/0.3/0.7 in the last one (exponential schedule, rate 8), 1000 samples per block.
#
# usage:
#   huggingface-cli download MediaTek-Research/GroupThink_4k --repo-type dataset --local-dir GroupThink_4k
#   GROUPTHINK_4K=GroupThink_4k/data/train.jsonl bash data_prep/build_training_data.sh
#   # Llama-3.3 text column (chat template of Llama-3.3):
#   TOKENIZER=meta-llama/Llama-3.3-70B-Instruct GROUPTHINK_4K=... bash data_prep/build_training_data.sh
#
# Then: TRAIN_DATA=$OUT/mixed/hf_dataset_<tokenizer> bash train/train_qwen2.5_32b.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GROUPTHINK_4K=${GROUPTHINK_4K:?set GROUPTHINK_4K to GroupThink_4k/data/train.jsonl}
S1K=${S1K:-simplescaling/s1K-1.1}
TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-0.5B-Instruct}   # chat template of the training text
OUT=${OUT:-training_data}

# 1. s1K-1.1 -> single/dual-thinker samples (length filter uses the Qwen2.5 tokenizer)
python "$SCRIPT_DIR/convert_s1k.py" --input "$S1K" --output "$OUT/s1k_variants" \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct --max-tokens-per-path 2800
python "$SCRIPT_DIR/build_s1k_sets.py" --input "$OUT/s1k_variants" --output "$OUT"

# 2. Curriculum mix
python "$SCRIPT_DIR/mix_datasets.py" \
  --inputs "$OUT/s1k_1_thinker/group_think_data.jsonl,$OUT/s1k_2_thinkers/group_think_data.jsonl,$GROUPTHINK_4K" \
  --initial-ratios 0.9,0.1,0.0 \
  --final-ratios 0.00,0.3,0.7 \
  --samples-per-epoch 1000 --epochs 20 \
  --decay-type exponential --decay-rate 8 \
  --seed 42 \
  --output "$OUT/mixed/group_think_data.jsonl"

# 3. Flatten into training text
python "$SCRIPT_DIR/convert_to_hf.py" --tokenizer "$TOKENIZER" \
  "$OUT/mixed/group_think_data.jsonl" "$OUT/mixed/hf_dataset_$(basename "$TOKENIZER")"
