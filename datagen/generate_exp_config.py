#!/usr/bin/env python3
"""
Script to generate experiment configurations for different datasets
based on a default configuration file.

Usage:
    python generate_exp_config.py [--default_config path] [--output_dir path]
"""

import os
import sys
import shutil
import argparse
import subprocess
from datetime import datetime
from pathlib import Path
import yaml
from rich import print


# Data path options
DATA_PATHS = {
    # Root directory holding the seed datasets (one `datasets.save_to_disk` folder per source).
    # Override with --data_path <dir>, or set GROUP_THINK_SEED_DATA.
    "local": os.environ.get("GROUP_THINK_SEED_DATA", "data/seed_data"),
}

# Dataset configurations (without hardcoded paths)
DATASETS = {
    # BBEH datasets
    "bbeh_boardgame_qa": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_boardgame_qa"
    },
    "bbeh_causal_understanding": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_causal_understanding"
    },
    "bbeh_dyck_languages": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_dyck_languages"
    },
    "bbeh_object_counting": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_object_counting"
    },
    "bbeh_spatial_reasoning": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_spatial_reasoning"
    },
    "bbeh_word_sorting": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_word_sorting"
    },
    "bbeh_zebra_puzzles": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_zebra_puzzles"
    },
    
    # Other bbeh
    "bbeh_boolean_expressions": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_boolean_expressions"
    },
    "bbeh_buggy_tables": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_buggy_tables"
    },
    "bbeh_disambiguation_qa": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_disambiguation_qa"
    },
    "bbeh_geometric_shapes": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_geometric_shapes"
    },
    "bbeh_hyperbaton": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_hyperbaton"
    },
    "bbeh_linguini": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_linguini"
    },
    "bbeh_movie_recommendation": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_movie_recommendation"
    },
    "bbeh_multistep_arithmetic": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_multistep_arithmetic"
    },
    "bbeh_nycc": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_nycc"
    },
    "bbeh_object_properties": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_object_properties"
    },
    "bbeh_sarc_triples": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_sarc_triples"
    },
    "bbeh_shuffled_objects": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_shuffled_objects"
    },
    "bbeh_sportqa": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_sportqa"
    },
    "bbeh_temporal_sequence": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_temporal_sequence"
    },
    "bbeh_time_arithmetic": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_time_arithmetic"
    },
    "bbeh_web_of_lies": {
        "name_or_path": "bbeh",
        "path_suffix": "bbeh",
        "split": "bbeh_web_of_lies"
    },
    
    # Other datasets
    "brainteaser": {
        "name_or_path": "brainteaser",
        # "path_suffix": "brain_teaser_hf_dataset",
        "path_suffix": "brainteaser",
        "split": None
    },
    "tom": {
        "name_or_path": "facebook/ExploreToM",
        # "path_suffix": "facebook/ExploreToM",
        "path_suffix": "explore_tom",
        "split": None
    },
    "mmlu_pro": {
        "name_or_path": "TIGER-Lab/MMLU-Pro",
        # "path_suffix": "TIGER-Lab/MMLU-Pro",
        "path_suffix": "mmlu_pro",
        "split": None
    },
    "big_math": {
        "name_or_path": "SynthLabsAI/Big-Math-RL-Verified",
        # "path_suffix": "SynthLabsAI/Big-Math-RL-Verified",
        "path_suffix": "big_math",
        "split": None
    },
    # "multiverse": {
    #     "name_or_path": "Multiverse4FM/Multiverse-1K",
    #     "path_suffix": "Multiverse4FM/Multiverse-1K",
    #     "split": None
    # },
    "debate_speeches": {
        "name_or_path": "ibm-research/debate_speeches",
        "path_suffix": "debate_speeches",
        "split": None
    }
}


def get_git_commit_id(short=True):
    """Get the current git commit ID"""
    try:
        cmd = ["git", "rev-parse", "HEAD"]
        if short:
            cmd.insert(2, "--short")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent, check=False)
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            return "unknown"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def load_yaml_config(file_path):
    """Load YAML configuration file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml_config(config, file_path):
    """Save configuration to YAML file"""
    with open(file_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, default_flow_style=False, indent=2, sort_keys=False)


def update_config_for_dataset(base_config, dataset_name, dataset_info, data_path_base):
    """Update the base configuration for a specific dataset"""
    config = base_config.copy()
    
    # Update experiment name
    config['experiment']['name'] = dataset_name
    
    # Update data configuration
    config['data']['name_or_path'] = dataset_info['name_or_path']
    config['data']['local_path'] = str(Path(data_path_base) / dataset_info['path_suffix'])
    
    if dataset_info['split']:
        config['data']['split'] = dataset_info['split']
    elif 'split' in config['data']:
        # Remove split if not needed for this dataset
        del config['data']['split']
    
    return config


def copy_shell_scripts(output_dir):
    """Copy and update shell scripts to the output directory"""
    script_dir = Path(__file__).parent
    
    # Try to find shell scripts in configs_250825 directory first
    configs_dir = script_dir / 'scripts/prod_gen'
    
    # Scripts to copy
    scripts = ['run.sh', 'run_analysis.sh', 'run_filter.sh', 'run_inpsect_exec_time.sh']
    
    for script in scripts:
        # First try configs_250825 directory, then current directory
        src_path = configs_dir / script if configs_dir.exists() else script_dir / script
        if src_path.exists():
            dst_path = output_dir / script
            shutil.copy2(src_path, dst_path)
            # Make executable
            dst_path.chmod(0o755)
            print(f"    Copied {script}")
        else:
            print(f"    Warning: {script} not found at {src_path}")
    
    # Copy analysis and filter scripts
    analysis_scripts = ['run_analysis.py', 'run_filter.py']
    for script in analysis_scripts:
        # First try configs_250825 directory, then current directory
        src_path = configs_dir / script if configs_dir.exists() else script_dir / script
        if src_path.exists():
            dst_path = output_dir / script
            shutil.copy2(src_path, dst_path)
            print(f"    Copied {script}")
        else:
            print(f"    Warning: {script} not found at {src_path}")


def update_shell_scripts(output_dir):
    """Update shell scripts to use correct paths"""
    
    # Update run_analysis.sh
    analysis_script = output_dir / 'run_analysis.sh'
    if analysis_script.exists():
        content = analysis_script.read_text()
        # Update to use local run_analysis.py
        content = content.replace('python run_analysis.py', 'python ./run_analysis.py')
        analysis_script.write_text(content)
    
    # Update run_filter.sh
    filter_script = output_dir / 'run_filter.sh'
    if filter_script.exists():
        content = filter_script.read_text()
        # Update to use local run_filter.py
        content = content.replace('python run_filter.py', 'python ./run_filter.py')
        filter_script.write_text(content)


def main():
    parser = argparse.ArgumentParser(description='Generate experiment configurations for different datasets')
    parser.add_argument('--default_config', 
                        default='default_config.yaml',
                        help='Path to the default configuration file (default: default_config.yaml)')
    parser.add_argument('--output_dir', 
                        default=None,
                        help='Output directory name (default: auto-generated with date and commit ID)')
    parser.add_argument('--datasets',
                        nargs='*',
                        choices=list(DATASETS.keys()) + ['all'],
                        default='all',
                        help='Datasets to generate configs for (default: all)')
    parser.add_argument('--data_path',
                        default='local',
                        help="Root directory of the seed datasets, or 'local' to use "
                             "$GROUP_THINK_SEED_DATA (default: data/seed_data)")
    
    args = parser.parse_args()
    
    # Validate default config exists
    default_config_path = Path(args.default_config)
    if not default_config_path.exists():
        print(f"Error: Default config file '{default_config_path}' not found")
        sys.exit(1)
    
    # Get data path base
    data_path_base = DATA_PATHS.get(args.data_path, args.data_path)
    print(f"Using data path: {data_path_base}")
    
    # Generate output directory name with automatic date and commit ID
    if args.output_dir is None:
        date_str = datetime.now().strftime('%y%m%d_%H%M%S')
        commit_id = get_git_commit_id(short=True)[:10]
        output_dir_name = f"config_{date_str}_{commit_id}"
    else:
        output_dir_name = args.output_dir
    
    output_dir = Path(output_dir_name)
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    print(f"Creating configurations in: {output_dir}")
    
    # Load base configuration
    print(f"Loading base configuration from: {default_config_path}")
    base_config = load_yaml_config(default_config_path)
    
    # Determine which datasets to process
    if args.datasets == 'all' or 'all' in args.datasets:
        datasets_to_process = DATASETS.keys()
    else:
        datasets_to_process = args.datasets
    
    # Generate configurations for each dataset
    print("Generating configurations...")
    for dataset_name in datasets_to_process:
        if dataset_name not in DATASETS:
            print(f"Warning: Unknown dataset '{dataset_name}', skipping...")
            continue
            
        print(f"  - {dataset_name}")
        dataset_info = DATASETS[dataset_name]
        
        # Update configuration for this dataset
        config = update_config_for_dataset(base_config, dataset_name, dataset_info, data_path_base)
        
        # Save configuration
        config_file = output_dir / f"config_{dataset_name}.yaml"
        save_yaml_config(config, config_file)
    
    # Copy shell scripts
    print("Copying shell scripts...")
    copy_shell_scripts(output_dir)
    
    # Update shell scripts with correct paths
    print("Updating shell scripts...")
    update_shell_scripts(output_dir)
    
    print("\nConfiguration generation complete!")
    print(f"Output directory: {output_dir}")
    print(f"Generated {len(datasets_to_process)} configurations")
    print("\nTo run experiments:")
    print(f"  cd {output_dir}")
    print("  ./run.sh")
    print("\nTo analyze results:")
    print(f"  cd {output_dir}")
    print("  ./run_analysis.sh")


if __name__ == "__main__":
    main()
