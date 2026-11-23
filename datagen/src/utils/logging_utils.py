import csv
import logging
import os
from datetime import datetime
import yaml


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
    if "hf" in model_name:
        logger.info(f"Model: {model_name} \n\nConfig:\n{model.config}")
    else:
        import pprint

        logger.info(f"Model: {model_name} \n\nAPI Config:\n")
        pprint.pprint(model.api_config, compact=True)


def log_chat_trace(orchestrator, drafter, chat, chat_name, timestep, logger):
    # Create the subdirectory path
    task_trace_dir = os.path.join(logger.trace_log_dir, chat_name)
    # Make sure the directory exists
    os.makedirs(task_trace_dir, exist_ok=True)
    # write chat log to the subdirectory
    chat.write_to_jsonl(os.path.join(task_trace_dir, f"trace.jsonl"))

    for role in chat.get_all_roles():
        if role.lower() == "orchestrator":
            prompt = orchestrator.build_prompt(
                role, chat.get_role_log(role), timestep, chat.apply_template
            )
        else:
            prompt = drafter.build_prompt(
                role, chat.get_role_log(role), timestep, chat.apply_template
            )
        with open(
            os.path.join(task_trace_dir, f"{role}_trace.log"), "w", encoding="utf-8"
        ) as f:
            if isinstance(prompt, list):
                prompt = chat.apply_template(prompt)
            f.write(prompt)


def log_chat_stats(chat, chat_name, logger):
    all_messages = chat.get_all_messages()
    stats = chat.sum_stats(all_messages)
    timestep = chat.get_current_timestep()

    results = {
        "timestep": timestep,
        **stats,
    }

    # Create the subdirectory path
    task_trace_dir = os.path.join(logger.trace_log_dir, chat_name)
    # Make sure the directory exists
    os.makedirs(task_trace_dir, exist_ok=True)

    # Write results to csv
    with open(os.path.join(task_trace_dir, "stats.csv"), "w") as f:
        writer = csv.DictWriter(f, fieldnames=results.keys())
        if timestep == 0:
            writer.writeheader()
        writer.writerow(results)
