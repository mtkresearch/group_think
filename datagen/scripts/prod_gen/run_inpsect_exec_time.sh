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

  cat $tmp_log_path | tail -n 1

done
wait

cd -