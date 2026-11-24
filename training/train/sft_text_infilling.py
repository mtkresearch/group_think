"""Group Think SFT (text-infilling format).

Launched with torchrun + FSDP; see train_qwen2.5_32b.sh and train_llama3.3_70b.sh.
"""
import os
import sys
import warnings
import logging
from dataclasses import asdict, dataclass, field
from typing import Optional

import torch
import torch.distributed as dist
import transformers
import trl
from datasets import load_from_disk

from utils import (
    SequentialSFTTrainer,
    setup_special_tokens,
    TEXT_INFILLING_SPECIAL_TOKENS,
    TextInfillingDataCollatorForCompletionOnlyLM,
    LLAMA_3_3_REPLACEMENTS,
)

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


@dataclass
class TrainingConfig:
    model_name: str = field(default="Qwen/Qwen2.5-32B-Instruct")
    block_size: int = field(default=32768)
    train_file_path: Optional[str] = field(default=None)
    # Column of the HF dataset holding the flattened Group Think text. If unset,
    # it is derived from the model family (see below).
    text_field: Optional[str] = field(default=None)


def train():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    parser = transformers.HfArgumentParser((TrainingConfig, trl.SFTConfig))
    config, args = parser.parse_args_into_dataclasses()
    logging.info(f"argv: {sys.argv}")
    logging.info(f"Training config: { {**asdict(config), **asdict(args)} }")

    # Used for all paper runs regardless of the CLI values.
    args.lr_scheduler_kwargs = {"min_lr": 1e-8}
    args.accelerator_config.gradient_accumulation_kwargs = {"sync_each_batch": True}

    # Model. For 70B, weights are loaded via FSDP cpu_ram_efficient_loading.
    if "70B" in config.model_name:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype="auto",
            attn_implementation="sdpa",
            use_cache=False,
        )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(config.model_name)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_name, use_fast=True
    )

    # Special tokens: Qwen2.5 gets four new tokens; Llama-3.3 reuses reserved ones.
    # Their embeddings are initialised from the embeddings of the tag words.
    if "Qwen2.5" in config.model_name:
        tokenizer = setup_special_tokens(
            model, tokenizer, TEXT_INFILLING_SPECIAL_TOKENS, strategy="add")
        default_field = "gt_flatten_Qwen2.5-0.5B-Instruct_thinker_id"
    elif "Llama-3.3" in config.model_name or "Llama-3.2" in config.model_name:
        tokenizer = setup_special_tokens(
            model, tokenizer, TEXT_INFILLING_SPECIAL_TOKENS,
            strategy="replace", replacement_map=LLAMA_3_3_REPLACEMENTS)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        default_field = "gt_flatten_Llama-3.3-70B-Instruct_thinker_id"
    else:
        raise NotImplementedError(f"Model {config.model_name} is not supported.")

    dataset_text_field = config.text_field or default_field
    args.dataset_text_field = dataset_text_field

    # Group Think attention mask + position ids. Loss is on the full sequence.
    collator = TextInfillingDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)

    dataset = load_from_disk(config.train_file_path)

    args.max_seq_length = config.block_size
    trainer = SequentialSFTTrainer(  # no shuffling: keeps the curriculum order
        model,
        train_dataset=dataset["train"] if "train" in dataset else dataset,
        eval_dataset=dataset["validation"] if "validation" in dataset else dataset,
        args=args,
        processing_class=tokenizer,
        dataset_text_field=dataset_text_field,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(output_dir=args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    train()
