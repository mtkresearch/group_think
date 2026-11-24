#!/usr/bin/env bash
# Run the paper's benchmark grid for one model.
#
# usage:
#   MODEL=ckpts/gt_Qwen2.5-32B DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
#   MODEL=Qwen/Qwen2.5-32B-Instruct MODE=cot DATA_DIR=eval_data bash inference/run_eval_benchmarks.sh
#
# MODE:
#   gt        Group Think model, NUM_PATHS thinkers (default)
#   base      base model, single chain
#   cot       base model, single chain with CoT prompt
#   parallel  base model, NUM_PATHS independent samples
#   parallel_cot  same with CoT prompt
#
# DATA_DIR holds one saved dataset per benchmark: brainteaser, explore_tom, mmlu_pro, math500, gpqa_diamond.
# Each run writes <OUTPUT_ROOT>/<mode>_<num_paths>/eval_outputs_<timestamp>/<dataset>_group_think_eval.jsonl,
# the input of evaluate/run_evaluation.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL=${MODEL:?set MODEL to a checkpoint or HF model id}
DATA_DIR=${DATA_DIR:?set DATA_DIR to the benchmark data directory}
MODE=${MODE:-gt}
OUTPUT_ROOT=${OUTPUT_ROOT:-eval_runs/$(basename "$MODEL")}
MAX_PATH_TOKENS=${MAX_PATH_TOKENS:-512}
DATASETS=${DATASETS:-"brainteaser explore_tom mmlu_pro math500 gpqa_diamond"}

case "$MODE" in
  gt)           MODE_ARGS=();                                             DEFAULT_PATHS="2 4 6 8 12 16" ;;
  base)         MODE_ARGS=(--use_base_inference);                         DEFAULT_PATHS="1" ;;
  cot)          MODE_ARGS=(--use_cot_baseline);                           DEFAULT_PATHS="1" ;;
  parallel)     MODE_ARGS=(--use_parallel_sampling);                      DEFAULT_PATHS="4 8 16" ;;
  parallel_cot) MODE_ARGS=(--use_parallel_sampling --use_cot_baseline);   DEFAULT_PATHS="4 8 16" ;;
  *) echo "unknown MODE=$MODE" >&2; exit 1 ;;
esac
NUM_PATHS=${NUM_PATHS:-$DEFAULT_PATHS}

# Examples per benchmark used in the paper (first N of each test split; -1 = all).
max_samples_for() {
  case "$1" in
    math500) echo 500 ;;
    gpqa_diamond) echo -1 ;;
    *) echo 200 ;;
  esac
}

for n in $NUM_PATHS; do
  out_dir="$OUTPUT_ROOT/${MODE}_${n}/eval_outputs_$(date +%Y%m%d_%H%M%S)"
  for ds in $DATASETS; do
    python "$SCRIPT_DIR/eval_benchmarks.py" \
      --model_path "$MODEL" \
      --data_dir "$DATA_DIR" \
      --datasets "$ds" \
      --max_samples "$(max_samples_for "$ds")" \
      --num_paths "$n" \
      --max_path_tokens "$MAX_PATH_TOKENS" \
      --shift 3000 \
      --k 1 --seeds 42 \
      --batch_size 2 \
      --system_prompt "You are participating in a group think session where multiple thinkers are answering the question in parallel resulting in concurrent thinking paths." \
      --output_dir "$out_dir" \
      --verbose \
      ${MODE_ARGS[@]+"${MODE_ARGS[@]}"}
  done
done
