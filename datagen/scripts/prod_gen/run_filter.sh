#!/bin/bash

# Simple filter script to filter samples based on referenceness criteria
# Usage: ./run_filter.sh <min_referenceness> <num_referencing_thinkers>

set -e

MIN_REF=${1:-2}
NUM_THINKERS=${2:-4}

# Create output directory name with parameters
OUTPUT_DIR="filtered_logs_ref${MIN_REF}_thinkers${NUM_THINKERS}"

echo "Filtering logs with min_referenceness=$MIN_REF and num_referencing_thinkers=$NUM_THINKERS..."
python run_filter.py logs $OUTPUT_DIR --min_referenceness $MIN_REF --num_referencing_thinkers $NUM_THINKERS

echo "Filtering complete! Check $OUTPUT_DIR/ for results."
