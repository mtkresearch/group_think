#!/usr/bin/env python3
"""
Script to merge multiple gtd_... datasets.

This script finds all group_think_data.jsonl and report.yaml files in input directories,
concatenates them, and saves the merged data to a timestamped output directory.

Usage:
    python merge_gtd_datasets.py <input_dirs> <output_prefix>

Args:
    input_dirs: Space-separated list of directories containing gtd datasets
    output_prefix: Prefix for the output directory (suffix will be timestamp)

Example:
    python merge_gtd_datasets.py gtd_4_thinkers_* gtd_8_thinkers_* merged_gtd
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
import yaml


def find_gtd_files(input_dirs: List[str]) -> tuple[List[str], List[str]]:
    """
    Find all group_think_data.jsonl and report.yaml files in the input directories.
    
    Args:
        input_dirs: List of input directory paths
        
    Returns:
        Tuple of (jsonl_files, yaml_files)
    """
    jsonl_files = []
    yaml_files = []
    
    for input_dir in input_dirs:
        input_path = Path(input_dir)
        if not input_path.exists():
            print(f"Warning: Directory {input_dir} does not exist, skipping...")
            continue
            
        if not input_path.is_dir():
            print(f"Warning: {input_dir} is not a directory, skipping...")
            continue
            
        # Find group_think_data.jsonl
        jsonl_file = input_path / "group_think_data.jsonl"
        if jsonl_file.exists():
            jsonl_files.append(str(jsonl_file))
            print(f"Found jsonl file: {jsonl_file}")
        else:
            print(f"Warning: No group_think_data.jsonl found in {input_dir}")
            
        # Find report.yaml
        yaml_file = input_path / "report.yaml"
        if yaml_file.exists():
            yaml_files.append(str(yaml_file))
            print(f"Found yaml file: {yaml_file}")
        else:
            print(f"Warning: No report.yaml found in {input_dir}")
    
    return jsonl_files, yaml_files


def merge_jsonl_files(jsonl_files: List[str]) -> List[Dict[str, Any]]:
    """
    Merge all jsonl files into a single list of dictionaries.
    
    Args:
        jsonl_files: List of paths to jsonl files
        
    Returns:
        List of merged data entries
    """
    merged_data = []
    
    for jsonl_file in jsonl_files:
        print(f"Reading {jsonl_file}...")
        try:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            merged_data.append(data)
                        except json.JSONDecodeError as e:
                            print(f"Warning: Invalid JSON on line {line_num} in {jsonl_file}: {e}")
                            continue
        except Exception as e:
            print(f"Error reading {jsonl_file}: {e}")
            continue
    
    print(f"Total merged entries: {len(merged_data)}")
    return merged_data


def merge_yaml_files(yaml_files: List[str]) -> Dict[str, Any]:
    """
    Merge all yaml files into a single dictionary.
    
    Args:
        yaml_files: List of paths to yaml files
        
    Returns:
        Merged yaml data as dictionary
    """
    merged_yaml = {
        'found': 0,
        'accepted': 0,
        'written': 0,
        'min_collab': None,
        'min_num_thinkers': None,
        'turn': None,
        'source_dirs': [],
        'samples': []
    }
    
    for yaml_file in yaml_files:
        print(f"Reading {yaml_file}...")
        try:
            with open(yaml_file, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                
                # Merge basic stats
                if 'found' in data:
                    merged_yaml['found'] += data['found']
                if 'accepted' in data:
                    merged_yaml['accepted'] += data['accepted']
                if 'written' in data:
                    merged_yaml['written'] += data['written']
                
                # Use the first non-None values for these fields
                if merged_yaml['min_collab'] is None and 'min_collab' in data:
                    merged_yaml['min_collab'] = data['min_collab']
                if merged_yaml['min_num_thinkers'] is None and 'min_num_thinkers' in data:
                    merged_yaml['min_num_thinkers'] = data['min_num_thinkers']
                if merged_yaml['turn'] is None and 'turn' in data:
                    merged_yaml['turn'] = data['turn']
                
                # Collect source directories
                if 'source_dir' in data:
                    merged_yaml['source_dirs'].append(data['source_dir'])
                
                # Merge samples
                if 'samples' in data:
                    merged_yaml['samples'].extend(data['samples'])
                    
        except Exception as e:
            print(f"Error reading {yaml_file}: {e}")
            continue
    
    # Update source_dir to be a list of all source directories
    if merged_yaml['source_dirs']:
        merged_yaml['source_dir'] = merged_yaml['source_dirs']
        del merged_yaml['source_dirs']
    
    print(f"Total merged samples: {len(merged_yaml['samples'])}")
    return merged_yaml


def save_merged_data(merged_data: List[Dict[str, Any]], 
                    merged_yaml: Dict[str, Any], 
                    output_dir: str) -> None:
    """
    Save the merged data to the output directory.
    
    Args:
        merged_data: Merged jsonl data
        merged_yaml: Merged yaml data
        output_dir: Output directory path
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save merged jsonl
    jsonl_output = output_path / "group_think_data.jsonl"
    print(f"Saving merged jsonl to {jsonl_output}...")
    with open(jsonl_output, 'w', encoding='utf-8') as f:
        for entry in merged_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    # Save merged yaml
    yaml_output = output_path / "report.yaml"
    print(f"Saving merged yaml to {yaml_output}...")
    with open(yaml_output, 'w', encoding='utf-8') as f:
        yaml.dump(merged_yaml, f, default_flow_style=False, allow_unicode=True)
    
    print(f"Successfully saved merged data to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge multiple gtd datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Merge specific directories
    python merge_gtd_datasets.py gtd_4_thinkers_debug_turn14_minc1_minn2_250916_103924 gtd_8_thinkers_debug_turn14_minc1_minn4_250916_171436 merged_gtd
    
    # Merge all gtd directories with wildcards (use shell expansion)
    python merge_gtd_datasets.py gtd_*_thinkers_* merged_gtd
        """
    )
    
    parser.add_argument('input_dirs', nargs='+', 
                       help='Input directories containing gtd datasets')
    parser.add_argument('output_prefix', 
                       help='Prefix for output directory (suffix will be timestamp)')
    
    args = parser.parse_args()
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    output_dir = f"{args.output_prefix}_{timestamp}"
    
    print(f"Input directories: {args.input_dirs}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Find all gtd files
    jsonl_files, yaml_files = find_gtd_files(args.input_dirs)
    
    if not jsonl_files:
        print("Error: No group_think_data.jsonl files found!")
        sys.exit(1)
    
    if not yaml_files:
        print("Error: No report.yaml files found!")
        sys.exit(1)
    
    print(f"\nFound {len(jsonl_files)} jsonl files and {len(yaml_files)} yaml files")
    print()
    
    # Merge the files
    merged_data = merge_jsonl_files(jsonl_files)
    merged_yaml = merge_yaml_files(yaml_files)
    
    # Save merged data
    save_merged_data(merged_data, merged_yaml, output_dir)
    
    print(f"\nMerge completed successfully!")
    print(f"Output directory: {output_dir}")
    print(f"Total entries: {len(merged_data)}")
    print(f"Total samples: {len(merged_yaml['samples'])}")


if __name__ == "__main__":
    main()
