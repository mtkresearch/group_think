#!/usr/bin/env bash
# Score inference outputs with evaluate.py.
#
# usage: bash evaluate/run_evaluation.sh <dir> [<dir> ...]
#   Each <dir> is searched for eval_outputs_* folders written by inference/run_eval_benchmarks.sh.
#   For every <dataset>_group_think_eval.jsonl in such a folder, this writes
#   <folder>/eval_score_<timestamp>/<folder name>_<dataset>_evaluated.jsonl
#
# env: OPENROUTER_API_KEY (required unless SKIP_JUDGE=true), MAX_CONCURRENCY (default 16)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAX_CONCURRENCY=${MAX_CONCURRENCY:-16}
SKIP_JUDGE=${SKIP_JUDGE:-false}
[ $# -ge 1 ] || { echo "usage: $0 <dir> [<dir> ...]" >&2; exit 1; }

extra=()
[ "$SKIP_JUDGE" = true ] && extra+=(--skip-judge)

for root in "$@"; do
  find "$root" -type d -name 'eval_outputs_*' -prune -print | sort | while read -r run_dir; do
    out_dir="$run_dir/eval_score_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$out_dir"
    for f in "$run_dir"/*_group_think_eval.jsonl; do
      [ -e "$f" ] || continue
      ds=$(basename "$f" _group_think_eval.jsonl)
      out="$out_dir/$(basename "$run_dir")_${ds}_evaluated.jsonl"
      echo "Evaluating $f -> $out"
      rm -f "$out"
      python "$SCRIPT_DIR/evaluate.py" --input "$f" --output "$out" \
        --max-concurrency "$MAX_CONCURRENCY" ${extra[@]+"${extra[@]}"}
    done
  done
done
