#!/usr/bin/env python3
"""
Script to filter out duplicates from group think dataset based on dataset_name.
Priority: 16 thinkers > random choice between 4/8 thinkers
"""

import json
import random
import argparse
import yaml
from collections import defaultdict
from pathlib import Path
from datetime import datetime


def filter_duplicates(input_file, output_file, seed=42):
    """
    Filter duplicates from the dataset based on the specified priority rules.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        seed: Random seed for reproducible results
    """
    random.seed(seed)
    
    # Group samples by dataset_name
    dataset_samples = defaultdict(list)
    
    print(f"Reading dataset from {input_file}...")
    with open(input_file, 'r') as f:
        for line_num, line in enumerate(f):
            if line_num % 1000 == 0:
                print(f"Processed {line_num} samples...")
            
            data = json.loads(line.strip())
            dataset_name = data['dataset_name']
            num_thinkers = len(data['group_traces'].keys())
            
            dataset_samples[dataset_name].append({
                'line_num': line_num,
                'num_thinkers': num_thinkers,
                'data': data
            })
    
    print(f"Total samples: {sum(len(samples) for samples in dataset_samples.values())}")
    print(f"Unique datasets: {len(dataset_samples)}")
    
    # Find datasets with duplicates
    duplicate_datasets = {k: v for k, v in dataset_samples.items() if len(v) > 1}
    print(f"Datasets with duplicates: {len(duplicate_datasets)}")
    
    # Filter duplicates according to priority rules
    filtered_samples = []
    removed_count = 0
    
    for dataset_name, samples in dataset_samples.items():
        if len(samples) == 1:
            # No duplicates, keep the sample
            filtered_samples.append(samples[0]['data'])
        else:
            # Has duplicates, apply filtering rules
            samples_16 = [s for s in samples if s['num_thinkers'] == 16]
            samples_4_8 = [s for s in samples if s['num_thinkers'] in [4, 8]]
            
            if samples_16:
                # Priority 1: If there's a sample with 16 thinkers, keep it
                selected = random.choice(samples_16)
                filtered_samples.append(selected['data'])
                removed_count += len(samples) - 1
                print(f"Dataset {dataset_name}: Kept 16-thinker sample, removed {len(samples) - 1} others")
            elif samples_4_8:
                # Priority 2: Randomly choose between 4 and 8 thinker samples
                selected = random.choice(samples_4_8)
                filtered_samples.append(selected['data'])
                removed_count += len(samples) - 1
                print(f"Dataset {dataset_name}: Randomly selected {selected['num_thinkers']}-thinker sample, removed {len(samples) - 1} others")
            else:
                # Fallback: randomly choose any sample
                selected = random.choice(samples)
                filtered_samples.append(selected['data'])
                removed_count += len(samples) - 1
                print(f"Dataset {dataset_name}: Randomly selected sample, removed {len(samples) - 1} others")
    
    # Create output directory if it doesn't exist
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write filtered dataset
    print(f"\nWriting filtered dataset to {output_file}...")
    with open(output_file, 'w') as f:
        for sample in filtered_samples:
            f.write(json.dumps(sample) + '\n')
    
    # Generate report
    report_data = {
        'filtering_info': {
            'timestamp': datetime.now().isoformat(),
            'input_file': str(input_file),
            'output_file': str(output_file),
            'random_seed': seed,
            'filtering_rules': {
                'priority_1': 'Keep 16-thinker samples when available',
                'priority_2': 'Randomly choose between 4/8-thinker samples when no 16-thinker sample exists',
                'fallback': 'Randomly choose any sample if no 4/8/16-thinker samples exist'
            }
        },
        'statistics': {
            'original_samples': sum(len(samples) for samples in dataset_samples.values()),
            'filtered_samples': len(filtered_samples),
            'removed_samples': removed_count,
            'unique_datasets': len(dataset_samples),
            'datasets_with_duplicates': len(duplicate_datasets)
        },
        'thinker_distribution': {
            'original': {},
            'filtered': {}
        }
    }
    
    # Calculate original thinker distribution
    original_thinker_counts = defaultdict(int)
    for samples in dataset_samples.values():
        for sample in samples:
            num_thinkers = sample['num_thinkers']
            original_thinker_counts[num_thinkers] += 1
    
    # Calculate filtered thinker distribution
    filtered_thinker_counts = defaultdict(int)
    for sample in filtered_samples:
        num_thinkers = len(sample['group_traces'].keys())
        filtered_thinker_counts[num_thinkers] += 1
    
    # Update report with correct distributions
    report_data['thinker_distribution']['original'] = dict(original_thinker_counts)
    report_data['thinker_distribution']['filtered'] = dict(filtered_thinker_counts)
    
    # Write report.yaml
    report_file = output_path.parent / 'report.yaml'
    print(f"Writing report to {report_file}...")
    with open(report_file, 'w') as f:
        yaml.dump(report_data, f, default_flow_style=False, sort_keys=False)
    
    print(f"\nFiltering complete!")
    print(f"Original samples: {sum(len(samples) for samples in dataset_samples.values())}")
    print(f"Filtered samples: {len(filtered_samples)}")
    print(f"Removed samples: {removed_count}")
    print(f"Original thinker distribution: {dict(original_thinker_counts)}")
    print(f"Filtered thinker distribution: {dict(filtered_thinker_counts)}")


def main():
    parser = argparse.ArgumentParser(description='Filter duplicates from group think dataset')
    parser.add_argument('--input', '-i', required=True, help='Input JSONL file path')
    parser.add_argument('--output', '-o', required=True, help='Output JSONL file path')
    parser.add_argument('--seed', '-s', type=int, default=42, help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file {args.input} does not exist")
        return 1
    
    filter_duplicates(args.input, args.output, args.seed)
    return 0


if __name__ == '__main__':
    exit(main())
