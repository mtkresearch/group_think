#!/usr/bin/env python3
"""
Runner script for the Few Words Orchestrator Algorithm

This script loads configuration from a file and runs the few words orchestrator algorithm
using the same logging and configuration infrastructure as the main datagen system.
"""

import asyncio
import argparse
import os
import json
import yaml
from pathlib import Path

from rich import print
from fwo_algo import FewWordsOrcheConfig, FewWordsOrchestrator
from thinking_about_thinking_prompts import *
from src.utils import (
    setup_logs,
    seed_everything,
    log_model_config,
)
from src.models.model_factory import ModelFactory
from src.data import get_dataset

_TAT_CFG=dict(v1=(thinking_about_thinking_prompts_v1, len(thinking_about_thinking_prompts_v1)), 
              v2=(thinking_about_thinking_prompts_v2, len(thinking_about_thinking_prompts_v2)), 
              v3=(thinking_about_thinking_prompts_v3, 6),
              v4=(thinking_about_thinking_prompts_v4, 4),
              v0_4=(thinking_about_thinking_prompts_v0_4, 1),
              v0_5=(thinking_about_thinking_prompts_v0_5, 4),
              v4_1=(thinking_about_thinking_prompts_v4_1, 4),
              v4_2=(thinking_about_thinking_prompts_v4_2, 4),
              v4_3=(thinking_about_thinking_prompts_v4_3, 8),
              v4_3_direction_correction=(thinking_about_thinking_prompts_v4_3_direction_correction, 3),
              v4_3_acting_personas=(thinking_about_thinking_prompts_v4_3_acting_personas, 4),
              v4_3_conversation=(thinking_about_thinking_prompts_v4_3_conversation, 3),
              v4_3_open_ended=(thinking_about_thinking_prompts_v4_3_open_ended, 3)
              )

def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True, help="Path to experiment config"
    )
    parser.add_argument("--logdir", default="logs", type=str)
    args = parser.parse_args()
    return args


def create_models_for_few_words(config_dict: dict, logger):
    """
    Create separate models for thinkers and orchestrator.
    
    Args:
        config_dict: Configuration dictionary
        logger: Logger instance
        
    Returns:
        Tuple of (thinker_model, orchestrator_model)
    """
    # Create thinker model
    thinker_model = ModelFactory.create_model(
        config_dict["thinker"]["model_name"],
        config_dict["thinker"]["model_config"]
    )
    
    # Create orchestrator model
    orchestrator_model = ModelFactory.create_model(
        config_dict["orchestrator"]["model_name"],
        config_dict["orchestrator"]["model_config"]
    )
    
    # Log model configurations if requested
    if config_dict["logging"]["log_response_stats"]:
        log_model_config(
            thinker_model,
            logger,
            model_name=f"{config_dict['thinker']['model_name']} (Thinker)"
        )
        log_model_config(
            orchestrator_model,
            logger,
            model_name=f"{config_dict['orchestrator']['model_name']} (Orchestrator)"
        )
    
    return thinker_model, orchestrator_model

class RunExperiments:
    def __init__(self, config, logger) -> None:
        self.config = config
        self.logger = logger
        
    async def run_few_words_experiment(self, sample_data):
        tat_prompts, init_len = _TAT_CFG[self.config['few_words']['thinking_about_thinking_prompts']]
        tat_init_prompts = tat_prompts[:init_len]
        tat_turn_prompts = tat_prompts[init_len:]
        # Create few words specific configuration
        few_words_config = FewWordsOrcheConfig(
            num_thinkers=self.config['few_words']['num_thinkers'],
            num_rounds=self.config['few_words']['num_rounds'],
            message_window=self.config['few_words']['message_window'],
            edit_last_m_words=self.config['few_words']['edit_last_m_words'],
            tag_every_j_words=self.config['few_words']['tag_every_j_words'],
            orche_judge_every_k_rounds=self.config['few_words']['orche_judge_every_k_rounds'],
            thinker_max_tokens=self.config['few_words']['thinker_max_tokens'],
            thinker_adapt_max_tokens=self.config['few_words']['thinker_adapt_max_tokens'],
            thinker_impl_max_tokens=self.config['few_words']['thinker_impl_max_tokens'],
            orchestrator_max_tokens=self.config['few_words']['orchestrator_max_tokens'],
            thinker_system_prompt=self.config['few_words']['thinker_system_prompt'],
            orchestrator_system_prompt=self.config['few_words']['orchestrator_system_prompt'],
            thinker_initial_instruction=self.config['few_words']['thinker_initial_instruction'],
            thinker_gen_instruction=self.config['few_words']['thinker_gen_instruction'],
            orchestrator_chop_instruction=self.config['few_words']['orchestrator_chop_instruction'],
            orchestrator_select_instruction=self.config['few_words']['orchestrator_select_instruction'],
            thinker_adapt_instruction=self.config['few_words']['thinker_adapt_instruction'],
            thinker_impl_instruction=self.config['few_words']['thinker_impl_instruction'],
            orchestrator_judge_instruction=self.config['few_words']['orchestrator_judge_instruction'],
            thinking_about_thinking_prompts=tat_turn_prompts,
            thinking_about_thinking_initial_prompts=tat_init_prompts,
            atomic_message_round=self.config['few_words']['atomic_message_round'],
            
            # use_orchestrator_initial_select=self.config['few_words']['use_orchestrator_initial_select'],
            orchestrator_initial_select_instruction=self.config['few_words']['orchestrator_initial_select_instruction'],
            thinker_initial_adapt_tat_instruction=self.config['few_words']['thinker_initial_adapt_tat_instruction'],
            thinker_initial_impl_tat_instruction=self.config['few_words']['thinker_initial_impl_tat_instruction'],
            thinker_initial_gen_w_tat_instruction=self.config['few_words']['thinker_initial_gen_w_tat_instruction'],
            
            use_thinker_adapt_gen_mode=self.config['few_words']['use_thinker_adapt_gen_mode'],
            thinker_adapt_gen_mode_adapt_instruction=self.config['few_words']['thinker_adapt_gen_mode_adapt_instruction'],
            thinker_adapt_gen_mode_gen_instruction=self.config['few_words']['thinker_adapt_gen_mode_gen_instruction'],
            thinker_adapt_gen_mode_initial_adapt_tat_instruction=self.config['few_words']['thinker_adapt_gen_mode_initial_adapt_tat_instruction'],
            thinker_adapt_gen_mode_initial_gen_w_tat_instruction=self.config['few_words']['thinker_adapt_gen_mode_initial_gen_w_tat_instruction'],

            use_thinker_ans_gen_mode=self.config['few_words']['use_thinker_ans_gen_mode'],
            thinker_ans_gen_instruction=self.config['few_words']['thinker_ans_gen_instruction'],
            orchestrator_turn_ans_eval_instruction=self.config['few_words']['orchestrator_turn_ans_eval_instruction'],
            
            use_prefill_logic=self.config['few_words']['use_prefill_logic'],
            thinker_prefill_gen_instruction=self.config['few_words']['thinker_prefill_gen_instruction'],
            thinker_adapt_gen_mode_prefill_gen_instruction=self.config['few_words']['thinker_adapt_gen_mode_prefill_gen_instruction'],
            
            use_open_ended_mode=self.config['few_words']['use_open_ended_mode'],

            use_orche_judge=self.config['few_words']['use_orche_judge'],

            use_orche_csa_mode=self.config['few_words']['use_orche_csa_mode'],
            orchestrator_initial_csa_instruction=self.config['few_words']['orchestrator_initial_csa_instruction'],
            orchestrator_csa_instruction=self.config['few_words']['orchestrator_csa_instruction'],

            # V2 micro-round & redundancy settings
            recent_workspace_rounds=self.config['few_words'].get('recent_workspace_rounds', 1),
            redundancy_check_every_k_rounds=self.config['few_words'].get('redundancy_check_every_k_rounds', 3),
            redundancy_similarity_threshold=self.config['few_words'].get('redundancy_similarity_threshold', 0.8),
            redundancy_check_instruction=self.config['few_words'].get('redundancy_check_instruction', ''),
            sentences_per_micro_turn=self.config['few_words'].get('sentences_per_micro_turn', 1),
            keep_incomplete_tail=self.config['few_words'].get('keep_incomplete_tail', False),
        )
        
        # Create models
        thinker_model, orchestrator_model = create_models_for_few_words(self.config, self.logger)
        
        self.logger.info(f"Starting Few Words Orchestrator with {few_words_config.num_thinkers} thinkers for {few_words_config.num_rounds} rounds")
        
        # Get log level from config
        log_level = self.config["logging"]["level"]
        
        # Create and run the algorithm
        algorithm = FewWordsOrchestrator(few_words_config, thinker_model, orchestrator_model, logger=self.logger)

        # Get question data from config or dataset
        chat_name="user_config"
        if sample_data is not None:
            # Use dataset sample
            sample, chat_name = sample_data
            question = sample.get("question", "")
            reference_answer = sample.get("reference_answer", "")
            golden_answer = sample.get("golden_answer", "")
            self.logger.info(f"Using dataset sample with question: {question}...")
        else:
            # Use config question
            few_words_data = self.config.get("few_words", {})
            question = few_words_data.get("question", "")
            use_open_ended_mode = few_words_data.get("use_open_ended_mode", "")
            if use_open_ended_mode:
                reference_answer = ""
                golden_answer = ""
            else:
                reference_answer = few_words_data.get("reference_answer", "")
                golden_answer = few_words_data.get("golden_answer", "")
            self.logger.info(f"Using config question: {question}")
        
        # Set output path for per-round saving
        chat_path = os.path.join(self.logger.trace_log_dir, chat_name, "few_words_chat.jsonl")
        os.makedirs(os.path.dirname(chat_path), exist_ok=True)
        summary_path = os.path.join(self.logger.trace_log_dir, chat_name, "few_words_summary.json")
        
        try:
            results = await algorithm.run(
                dataset_name=chat_name,
                question=question,
                ref_answer=reference_answer,
                golden_answer=golden_answer,
                chat_path=chat_path,
                summary_path=summary_path
            )
        except Exception as e:
            self.logger.info(f"Failled to complete - {chat_name} - due to {e}")


    async def run_with_semaphore(self, sample_data, semaphore):
        async with semaphore:
            await self.run_few_words_experiment(sample_data)

    async def run_batch(self, batch, semaphore):
        tasks = [
            self.run_with_semaphore(sample_data, semaphore)
            for sample_data in batch
        ]
        await asyncio.gather(*tasks)


def main():
    """Main function to run the few words orchestrator experiment"""
    # Parse arguments using the same infrastructure as run_datagen.py
    args = parse_args()
    print(args)
    # Load configuration
    config = load_config(args.config)
    print(config)
    # Set seed
    seed_everything(config["experiment"]["seed"])
    
    # Setup logging using the same infrastructure
    logger = setup_logs(config, args.logdir)
    logger.info(f"Starting Few Words Orchestrator experiment: {config['experiment']['name']}")
    
    # Check if few_words configuration exists
    if "few_words" not in config:
        logger.error("Configuration must contain 'few_words' section")
        logger.error("Please add few_words configuration to your config file")
        return
    
    logger.info("Creating Few Words Orchestrator configuration...")
    
    
    # Load dataset if requested
    sample_batch = [None]   # default to use the question, reference_answer, golden_answer section in config
    if "data" in config and config["data"]["use_dataset"]:
        logger.info("Loading dataset...")
        # Create a copy of data config without the few_words specific fields
        dataset_config = {k: v for k, v in config["data"].items() 
                         if k not in ["use_dataset", "sample"]}
        data = get_dataset(seed=logger.seed, **dataset_config)

        # Get the specified sample(s) from config
        sample_ids = config["data"]["sample"]
        logger.info(f"Total number - {len(data)} samples to draw from")
        if isinstance(sample_ids, list):
            if len(sample_ids) > 1:
                logger.warning(f"Multiple samples specified ({sample_ids}), but only using the first one")
            
            sample_batch = []
            for sample_idx in sample_ids:
                if sample_idx >= len(data):
                    logger.warn(f"Sample index {sample_idx} is out of range (dataset has {len(data)} samples). Skipping ....")
                    continue
                
                sample_batch.append(data[sample_idx])
        elif isinstance(sample_ids, int):
            if sample_ids == -1:
                for i in range(len(data)):
                    sample_batch.append(data[i])
                logger.info(f"....use the full dataset with {len(sample_batch)} samples.")
            else:
                assert sample_ids < len(data)
                sample_batch = [data[sample_ids]]
        elif isinstance(sample_ids, dict):
            from_idx = sample_ids['from_idx']
            to_idx = sample_ids['to_idx']
            sample_batch = []
            for i in range(from_idx, to_idx + 1):
                if i < len(data):
                    sample_batch.append(data[i])
            logger.info(f".... use [{from_idx}, {to_idx}] samples from the dataset. Total {len(sample_batch)} samples.")
        else:
            raise NotImplementedError(f"Cannot identify sample - {sample_ids}")
    # Run the experiment
    
    semaphore = asyncio.Semaphore(config["dataloader"].pop("max_concurrent_tasks"))
    program = RunExperiments(config, logger)
    asyncio.run(program.run_batch(sample_batch, semaphore))
    
    logger.info("Few Words Orchestrator experiment completed successfully!")


if __name__ == "__main__":
    main()