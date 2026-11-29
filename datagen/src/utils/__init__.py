"""Experiment logging and seeding for run_fwo.py."""
import logging
import os
import pprint
import random
from datetime import datetime

import numpy as np
import yaml


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)


def setup_logs(config, default_logdir="logs"):
    # Timestamped experiment folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = config["experiment"]["name"]
    experiment_folder = os.path.join(default_logdir, f"{experiment_name}_{timestamp}")
    os.makedirs(experiment_folder, exist_ok=True)

    # Save config as YAML
    config_path = os.path.join(experiment_folder, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    # Set up main log file
    log_file = os.path.join(experiment_folder, "experiment.log")
    log_level = getattr(logging, config.get("logging", {}).get("level", "INFO"))

    logger = logging.getLogger(experiment_name)
    logger.setLevel(log_level)
    logger.propagate = False

    # Remove existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(log_level)
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(log_level)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

    logger.addHandler(ch)
    logger.addHandler(fh)

    # Create trace_log subfolder
    trace_log_dir = os.path.join(experiment_folder, "trace_log")
    os.makedirs(trace_log_dir, exist_ok=True)

    # Attach paths for convenience
    logger.experiment_folder = experiment_folder
    logger.trace_log_dir = trace_log_dir
    logger.log_response_stats = config.get("log_response_stats", True)
    logger.seed = config["experiment"]["seed"]

    return logger


def log_model_config(model, logger, model_name=""):
    logger.info(f"Model: {model_name} \n\nAPI Config:\n")
    pprint.pprint(model.api_config, compact=True)
