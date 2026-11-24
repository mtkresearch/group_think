#!/usr/bin/env bash
# Group Think SFT for Qwen/Qwen2.5-32B-Instruct on one 8-GPU node.
# Paper run: 8 GPUs x micro-batch 2 x grad-accum 16 = 256 sequences/step (~4M tokens), 78 steps.
#
# usage: TRAIN_DATA=/path/to/hf_dataset OUTPUT_DIR=ckpts/... bash train/train_qwen2.5_32b.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL=${MODEL:-Qwen/Qwen2.5-32B-Instruct}
TRAIN_DATA=${TRAIN_DATA:?set TRAIN_DATA to the hf_dataset built by data preparation}
OUTPUT_DIR=${OUTPUT_DIR:-ckpts/gt_$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S)}
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L | wc -l)}

torchrun --nproc-per-node "$NUM_GPUS" --master_port 12345 \
    "$SCRIPT_DIR/sft_text_infilling.py" \
    --model_name="$MODEL" \
    --train_file_path="$TRAIN_DATA" \
    --block_size=16384 \
    --per_device_train_batch_size=2 \
    --per_device_eval_batch_size=2 \
    --gradient_accumulation_steps=16 \
    --num_train_epochs=1 \
    --learning_rate=5e-6 \
    --lr_scheduler_type=cosine_with_min_lr \
    --lr_scheduler_kwargs='{"min_lr": 1e-8}' \
    --warmup_ratio=0.05 \
    --weight_decay=1e-4 \
    --adam_beta1=0.9 \
    --adam_beta2=0.95 \
    --bf16=True \
    --gradient_checkpointing=True \
    --eval_strategy=no \
    --logging_steps=1 \
    --save_strategy=steps \
    --save_steps=16 \
    --save_only_model=True \
    --output_dir="$OUTPUT_DIR" \
    --report_to=tensorboard \
    --fsdp="full_shard auto_wrap" \
    --fsdp_config="$SCRIPT_DIR/fsdp_config_qwen_cpu.json" \
    --accelerator_config='{"gradient_accumulation_kwargs": {"sync_each_batch": true}}'
