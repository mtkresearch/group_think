#!/usr/bin/env bash
# Aggregate every *_evaluated.jsonl under <dir> and print the paper metrics table.
#
# usage: bash evaluate/extract_all_scores.sh <dir>
#   writes <file>.scores.json next to each *_evaluated.jsonl and <dir>/metrics_table.csv
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root=${1:?usage: $0 <dir>}

find "$root" -type f -name '*_evaluated.jsonl' | sort | while read -r f; do
  python "$SCRIPT_DIR/extract_eval_scores.py" -i "$f" -o "${f%.jsonl}.scores.json"
done
python "$SCRIPT_DIR/extract_metrics_table.py" -b "$root"
