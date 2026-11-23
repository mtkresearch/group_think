#!/usr/bin/env bash
config_path=${PWD##*/}
# echo $config_path

# Record total execution start time
total_start_time=$(date +%s)
echo "Starting execution of all configs at $(date)"

cd ..
for config in $config_path/*.yaml; do
  base=$(basename "$config" .yaml)
  name=${base#config_}

  tmp_log_path="$config_path/output_run_${name}.log"

  echo "Running with $base from $config_path"
  {
    start_time=$(date +%s)

    # Run the python script
    echo "python3 run_fwo.py --config "$config" --logdir $config_path/logs"
    python3 run_fwo.py --config "$config" --logdir $config_path/logs

    end_time=$(date +%s)
    elapsed=$(( end_time - start_time ))
    echo "Execution with $base took ${elapsed} seconds."
  } > "$config_path/output_run_${name}.log" 2>&1 &


done
wait

# Calculate and log total execution time
total_end_time=$(date +%s)
total_elapsed=$(( total_end_time - total_start_time ))
echo "All executions completed at $(date)"
echo "Total execution time: ${total_elapsed} seconds ($(( total_elapsed / 60 )) minutes and $(( total_elapsed % 60 )) seconds)"

# Also log to a summary file
echo "$(date): Total execution time: ${total_elapsed} seconds" >> "$config_path/execution_summary.log"

cd -