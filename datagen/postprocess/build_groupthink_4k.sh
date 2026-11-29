#!/bin/bash
# Recipe used to build GroupThink_4k from raw data-generation logs.
#
# Raw logs are the `logs/` folders written by `run_fwo.py` (one `few_words_summary.json`
# per sample). We generated them separately for 4, 8 and 16 thinkers:
#   RAW_4   : 4 thinkers,  filtered at turn index 14, ~32 tokens per turn
#   RAW_8   : 8 thinkers,  filtered at turn index 14, ~32 tokens per turn
#   RAW_16A : 16 thinkers, filtered at turn index 14, ~32 tokens per turn
#   RAW_16B, RAW_16C : 16 thinkers, filtered at turn index 5, ~64 tokens per turn
#
# Steps
#   1. Filter each run by judge scores (correctness + min. number of collaborative thinkers)
#      and by a token-budget sanity check -> group_think_data.jsonl
#   2. Merge the filtered runs
#   3. De-duplicate questions (prefer 16-thinker samples, else pick randomly between 4/8)
#
# Usage:
#   RAW_4=... RAW_8=... RAW_16A=... RAW_16B=... RAW_16C=... bash build_groupthink_4k.sh
set -e

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-0.5B-Instruct}
OUT=${OUT:-groupthink_4k_build}
MIN_COLLAB=1
TOKEN_RATIO=0.05

mkdir -p "$OUT" && cd "$OUT"

convert() {  # <raw_dir> <out_prefix> <min_num_thinkers> <turn> <n_toks_per_turn>
    python3 "$SCRIPT_DIR/run_convert_raw_data_to_gt_data.py" \
        --tokenizer "$TOKENIZER" \
        --min-collab $MIN_COLLAB \
        --min-num-thinkers "$3" \
        --turn "$4" \
        --n_toks_per_turn "$5" \
        --token-ratio $TOKEN_RATIO \
        "$1" "$2"
}

# 1. Filter
convert "${RAW_4:?}"   gtd_4_thinkers  2 14 32
convert "${RAW_8:?}"   gtd_8_thinkers  4 14 32
convert "${RAW_16A:?}" gtd_16_thinkers_a 8 14 32
convert "${RAW_16B:?}" gtd_16_thinkers_b 8 5  64
convert "${RAW_16C:?}" gtd_16_thinkers_c 8 5  64

# 2. Merge
python3 "$SCRIPT_DIR/merge_gtd_datasets.py" gtd_4_thinkers_* gtd_8_thinkers_* gtd_16_thinkers_* merged_4_8_16_thinkers
MERGED=$(ls -td merged_4_8_16_thinkers_* | head -1)

# 3. De-duplicate -> GroupThink_4k
mkdir -p groupthink_4k
python3 "$SCRIPT_DIR/filter_gtd_duplicates.py" \
    --input "$MERGED/group_think_data.jsonl" \
    --output groupthink_4k/group_think_data.jsonl \
    --seed 42

echo "Done: $OUT/groupthink_4k/group_think_data.jsonl"
