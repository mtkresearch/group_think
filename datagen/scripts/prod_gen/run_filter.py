#!/usr/bin/env python3
"""
Filter program to select samples based on correctness and referenceness criteria
"""

import json
import os
import shutil
import argparse
from pathlib import Path

def find_summary_files(logs_dir):
    """Find all few_words_summary.json files in the logs directory"""
    summary_files = []
    for root, dirs, files in os.walk(logs_dir):
        if 'few_words_summary.json' in files:
            summary_files.append(os.path.join(root, 'few_words_summary.json'))
    return summary_files

def check_sample_criteria(file_path, min_referenceness, num_referencing_thinkers):
    """Check if a sample meets the filtering criteria"""
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Extract evaluation metrics
    evaluations = data.get('evaluations', {})
    judge_golden_score = evaluations['judge_golden_score']
    judge_referenceness = evaluations['judge_referenceness']
    
    if not judge_golden_score or not judge_referenceness:
        return False
    
    # Get the structure: thinker_id -> [turn0_score, turn1_score, ...]
    if not isinstance(judge_golden_score, dict) or not isinstance(judge_referenceness, dict):
        return False
    
    # Find the maximum number of turns
    max_turns = 0
    for thinker_scores in judge_golden_score.values():
        if isinstance(thinker_scores, list):
            max_turns = max(max_turns, len(thinker_scores))
    
    # Check each turn
    for turn_idx in range(max_turns):
        # Check condition 1: at least one thinker has correct answer
        has_correct_answer = False
        for thinker_id, thinker_scores in judge_golden_score.items():
            if isinstance(thinker_scores, list) and turn_idx < len(thinker_scores):
                score = thinker_scores[turn_idx]
                if score == 1:  # Correct answer
                    has_correct_answer = True
                    break
        
        if not has_correct_answer:
            continue  # This turn doesn't meet condition 1, check next turn
        
        # Check condition 2: sufficient number of thinkers with high referenceness
        referencing_thinkers_count = 0
        for thinker_id, thinker_scores in judge_referenceness.items():
            if isinstance(thinker_scores, list) and turn_idx < len(thinker_scores):
                score = thinker_scores[turn_idx]
                if score is not None and score >= min_referenceness:
                    referencing_thinkers_count += 1
        
        # If this turn meets both conditions, the sample is admissible
        if referencing_thinkers_count >= num_referencing_thinkers:
            return True
    
    return False

def copy_file_maintaining_structure(src_path, logs_dir, output_dir):
    """Copy file maintaining the directory structure relative to logs_dir"""
    
    # Get relative path from logs_dir
    rel_path = os.path.relpath(src_path, logs_dir)
    
    # Create destination path
    dst_path = os.path.join(output_dir, rel_path)
    
    # Create destination directory if it doesn't exist
    dst_dir = os.path.dirname(dst_path)
    os.makedirs(dst_dir, exist_ok=True)
    
    # Copy the file
    shutil.copy2(src_path, dst_path)
    
    return dst_path

def main():
    parser = argparse.ArgumentParser(description='Filter few_words_summary.json files based on correctness and referenceness criteria')
    parser.add_argument('log_dir', help='Path to the logs directory')
    parser.add_argument('output_dir', help='Directory where filtered files will be copied')
    parser.add_argument('--min_referenceness', type=float, required=True,
                       help='Minimal referenceness score required')
    parser.add_argument('--num_referencing_thinkers', type=int, required=True,
                       help='Minimal number of thinkers who must have referenceness >= min_referenceness')
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.log_dir):
        print(f"Error: Log directory '{args.log_dir}' does not exist")
        return 1
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Filtering logs from: {args.log_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Min referenceness: {args.min_referenceness}")
    print(f"Min referencing thinkers: {args.num_referencing_thinkers}")
    print()
    
    # Find all summary files
    print("Finding summary files...")
    summary_files = find_summary_files(args.log_dir)
    print(f"Found {len(summary_files)} summary files")
    
    if not summary_files:
        print("No few_words_summary.json files found")
        return 1
    
    # Filter files
    print("Filtering samples...")
    admissible_count = 0
    
    for file_path in summary_files:
        try:
            if check_sample_criteria(file_path, args.min_referenceness, args.num_referencing_thinkers):
                # Copy the file maintaining directory structure
                dst_path = copy_file_maintaining_structure(file_path, args.log_dir, args.output_dir)
                admissible_count += 1
                print(f"✓ Copied: {os.path.relpath(file_path, args.log_dir)}")
        except Exception as e:
            print(f"✗ Error processing {file_path}: {e}")
    
    print()
    print(f"Filtering complete!")
    print(f"Total files processed: {len(summary_files)}")
    print(f"Admissible files: {admissible_count}")
    print(f"Filtered files saved to: {args.output_dir}")
    
    return 0

if __name__ == "__main__":
    exit(main())
