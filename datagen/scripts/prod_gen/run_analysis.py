#!/usr/bin/env python3
"""
Analysis script for few_words_summary.json files
Simple and functional approach as requested
"""

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
import argparse

# Configure matplotlib for better plots
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11
sns.set_style("whitegrid")

def find_summary_files(logs_dir):
    """Find all few_words_summary.json files in the logs directory"""
    summary_files = []
    for root, dirs, files in os.walk(logs_dir):
        if 'few_words_summary.json' in files:
            summary_files.append(os.path.join(root, 'few_words_summary.json'))
    return summary_files

def load_gt_data_file(gt_data_path):
    """Load data from group_think_data.jsonl file"""
    data_items = []
    with open(gt_data_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                data_items.append(data)
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
                continue
    return data_items

def extract_data_from_summary(file_path):
    """Extract relevant data from a single summary file (raw format)"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract basic info
    dataset_name = data.get('dataset_name', 'unknown')
    
    # Extract costs data
    costs = data.get('costs', {})
    
    # Extract evaluation metrics (judge scores) from evaluations section
    evaluations = data.get('evaluations', {})
    judge_data = {}
    for key in ['judge_golden_score', 'judge_ref_score', 'judge_collaborative', 
                'judge_referenceness', 'judge_repetition', 'judge_inner_voice_adherence']:
        if key in evaluations:
            judge_data[key] = evaluations[key]
    
    # Extract group traces to count turns
    group_traces = data.get('group_traces', {})
    
    return {
        'file_path': file_path,
        'dataset_name': dataset_name,
        'costs': costs,
        'judge_data': judge_data,
        'group_traces': group_traces
    }

def extract_data_from_gt_item(gt_item):
    """Extract relevant data from a single gt_data item"""
    # Extract basic info
    dataset_name = gt_item.get('dataset_name', 'unknown')
    
    # GT data doesn't have costs, so use empty dict
    costs = {}
    
    # Extract evaluation metrics (judge scores) from evaluations section
    evaluations = gt_item.get('evaluations', {})
    judge_data = {}
    for key in ['judge_golden_score', 'judge_ref_score', 'judge_collaborative', 
                'judge_referenceness', 'judge_repetition', 'judge_inner_voice_adherence']:
        if key in evaluations:
            judge_data[key] = evaluations[key]
    
    # Extract group traces - GT data has single strings, need to convert to list format
    group_traces_raw = gt_item.get('group_traces', {})
    group_traces = {}
    for thinker_id, trace_text in group_traces_raw.items():
        # Convert single string to list format for compatibility
        group_traces[thinker_id] = [trace_text] if isinstance(trace_text, str) else []
    
    return {
        'file_path': 'gt_data_item',  # No file path for gt_data items
        'dataset_name': dataset_name,
        'costs': costs,
        'judge_data': judge_data,
        'group_traces': group_traces
    }

def group_dataset_by_category(dataset_name):
    """Group datasets by their main category"""
    dataset_simple = dataset_name.split('/')[-1]
    
    if 'MMLU-Pro' in dataset_simple:
        return 'MMLU-Pro'
    elif 'bbeh_' in dataset_simple:
        return 'BBEH'
    elif 'brainteaser' in dataset_simple:
        return 'BrainTeaser'
    elif 'ExploreToM' in dataset_simple:
        return 'ExploreToM'
    else:
        return 'Other'

def get_num_thinkers(group_traces):
    """Get the number of thinkers from group traces"""
    if not group_traces:
        return 0
    return len(group_traces)

def calculate_cost_metrics(costs_data):
    """Calculate cost metrics for a single sample"""
    total_cost = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_time = 0
    
    thinker_cost = 0
    thinker_input_tokens = 0
    thinker_output_tokens = 0
    thinker_time = 0
    
    orchestrator_cost = 0
    orchestrator_input_tokens = 0
    orchestrator_output_tokens = 0
    orchestrator_time = 0
    
    for step_name, step_data in costs_data.items():
        cost = step_data.get('cost', 0)
        in_tokens = step_data.get('in_tokens', 0)
        out_tokens = step_data.get('out_tokens', 0)
        time_taken = step_data.get('time_taken', 0)
        
        total_cost += cost
        total_input_tokens += in_tokens
        total_output_tokens += out_tokens
        total_time += time_taken
        
        if 'thinker' in step_name:
            thinker_cost += cost
            thinker_input_tokens += in_tokens
            thinker_output_tokens += out_tokens
            thinker_time += time_taken
        elif 'orche' in step_name:
            orchestrator_cost += cost
            orchestrator_input_tokens += in_tokens
            orchestrator_output_tokens += out_tokens
            orchestrator_time += time_taken
    
    return {
        'total_cost': total_cost,
        'total_input_tokens': total_input_tokens,
        'total_output_tokens': total_output_tokens,
        'total_time': total_time,
        'thinker_cost': thinker_cost,
        'thinker_input_tokens': thinker_input_tokens,
        'thinker_output_tokens': thinker_output_tokens,
        'thinker_time': thinker_time,
        'orchestrator_cost': orchestrator_cost,
        'orchestrator_input_tokens': orchestrator_input_tokens,
        'orchestrator_output_tokens': orchestrator_output_tokens,
        'orchestrator_time': orchestrator_time
    }

def extract_metrics_by_turn(judge_data):
    """Extract metrics for each turn"""
    turn_metrics = []
    
    if not judge_data:
        return turn_metrics
    
    # Get the structure: thinker_id -> [turn0_score, turn1_score, ...]
    sample_metric = next(iter(judge_data.values()))
    if isinstance(sample_metric, dict):
        # Find the maximum number of turns across all thinkers
        max_turns = 0
        for thinker_scores in sample_metric.values():
            if isinstance(thinker_scores, list):
                max_turns = max(max_turns, len(thinker_scores))
        
        # Extract metrics for each turn (turn numbering starts from 1)
        for turn_idx in range(max_turns):
            turn_data = {'turn': turn_idx + 1}
            
            for metric_name, metric_data in judge_data.items():
                if isinstance(metric_data, dict):
                    # Collect all non-null scores for this turn across all thinkers
                    turn_scores = []
                    for thinker_id, thinker_scores in metric_data.items():
                        if isinstance(thinker_scores, list) and turn_idx < len(thinker_scores):
                            score = thinker_scores[turn_idx]
                            if score is not None:
                                # Handle binary metrics (judge_golden_score, judge_ref_score)
                                if metric_name in ['judge_golden_score', 'judge_ref_score']:
                                    if score not in [0, 1] and not (score < 0):  # Negative values are expected debug indicators
                                        print(f"WARNING: {metric_name} has non-binary value {score} for thinker {thinker_id} at turn {turn_idx + 1}. Clipping to [0, 1].")
                                    clipped_score = min(max(score, 0), 1)
                                # Handle continuous metrics (judge_collaborative, judge_referenceness, judge_repetition)
                                else:
                                    if score < 0:
                                        print(f"WARNING: {metric_name} has negative value {score} for thinker {thinker_id} at turn {turn_idx + 1}. Clipping to 0.")
                                    clipped_score = max(score, 0)  # Only clip negative values, no upper bound
                                turn_scores.append(clipped_score)
                    
                    # Calculate average score for this turn (if any evaluations exist)
                    if turn_scores:
                        turn_data[metric_name] = sum(turn_scores) / len(turn_scores)
                    else:
                        turn_data[metric_name] = None
            
            turn_metrics.append(turn_data)
    
    return turn_metrics

def create_cost_analysis(all_data, output_dir):
    """Create cost analysis plots and summary"""
    
    # Prepare data for cost analysis
    cost_records = []
    for item in all_data:
        cost_metrics = calculate_cost_metrics(item['costs'])
        cost_metrics['dataset_name'] = item['dataset_name']
        cost_metrics['dataset_category'] = group_dataset_by_category(item['dataset_name'])
        cost_metrics['file_path'] = item['file_path']
        cost_records.append(cost_metrics)
    
    cost_df = pd.DataFrame(cost_records)
    
    # Save detailed cost data
    cost_df.to_csv(os.path.join(output_dir, 'detailed_costs.csv'), index=False)
    
    # Create throughput summary grouped by dataset category
    throughput_summary = cost_df.groupby('dataset_category').agg({
        'total_input_tokens': 'sum',
        'total_output_tokens': 'sum',
        'total_time': 'sum',
        'thinker_input_tokens': 'sum',
        'thinker_output_tokens': 'sum',
        'thinker_time': 'sum',
        'orchestrator_input_tokens': 'sum',
        'orchestrator_output_tokens': 'sum',
        'orchestrator_time': 'sum',
        'total_cost': 'sum'
    })
    
    # Calculate tokens per second
    throughput_summary['total_tokens_per_sec'] = (
        throughput_summary['total_input_tokens'] + throughput_summary['total_output_tokens']
    ) / throughput_summary['total_time']
    
    throughput_summary['thinker_tokens_per_sec'] = (
        throughput_summary['thinker_input_tokens'] + throughput_summary['thinker_output_tokens']
    ) / throughput_summary['thinker_time']
    
    throughput_summary['orchestrator_tokens_per_sec'] = (
        throughput_summary['orchestrator_input_tokens'] + throughput_summary['orchestrator_output_tokens']
    ) / throughput_summary['orchestrator_time']
    
    # Create throughput plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Thinker vs Orchestrator throughput
    dataset_categories = throughput_summary.index
    thinker_throughput = throughput_summary['thinker_tokens_per_sec']
    orchestrator_throughput = throughput_summary['orchestrator_tokens_per_sec']
    
    x = np.arange(len(dataset_categories))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, thinker_throughput, width, label='Thinker', alpha=0.8)
    bars2 = ax1.bar(x + width/2, orchestrator_throughput, width, label='Orchestrator', alpha=0.8)
    
    ax1.set_xlabel('Dataset Category')
    ax1.set_ylabel('Tokens per Second')
    ax1.set_title('Throughput by Component')
    ax1.set_xticks(x)
    ax1.set_xticklabels(dataset_categories, rotation=45, ha='right')
    ax1.legend()
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    # Total cost by dataset category
    total_costs = throughput_summary['total_cost']
    bars3 = ax2.bar(range(len(dataset_categories)), total_costs, alpha=0.8, color='green')
    ax2.set_xlabel('Dataset Category')
    ax2.set_ylabel('Total Cost ($)')
    ax2.set_title('Total Cost by Dataset Category')
    ax2.set_xticks(range(len(dataset_categories)))
    ax2.set_xticklabels(dataset_categories, rotation=45, ha='right')
    
    # Add value labels
    for bar in bars3:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'${height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cost_throughput_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create cost summary markdown
    total_cost_all = cost_df['total_cost'].sum()
    total_samples = len(cost_df)
    avg_cost_per_sample = total_cost_all / total_samples if total_samples > 0 else 0
    
    # Calculate overall statistics
    total_thinker_input = cost_df['thinker_input_tokens'].sum()
    total_thinker_output = cost_df['thinker_output_tokens'].sum()
    total_orchestrator_input = cost_df['orchestrator_input_tokens'].sum()
    total_orchestrator_output = cost_df['orchestrator_output_tokens'].sum()
    total_thinker_time = cost_df['thinker_time'].sum()
    total_orchestrator_time = cost_df['orchestrator_time'].sum()
    
    summary_text = f"""# Cost Analysis Summary

## Overall Statistics
- **Total Cost**: ${total_cost_all:.4f}
- **Total Samples**: {total_samples}
- **Average Cost per Sample**: ${avg_cost_per_sample:.4f}
- **Total Input Tokens to Thinker**: {total_thinker_input:,.0f}
- **Total Output Tokens by Thinker**: {total_thinker_output:,.0f}
- **Total Input Tokens to Orchestrator**: {total_orchestrator_input:,.0f}
- **Total Output Tokens by Orchestrator**: {total_orchestrator_output:,.0f}
- **Total Time Spent by Thinker**: {total_thinker_time:.1f} seconds
- **Total Time Spent by Orchestrator**: {total_orchestrator_time:.1f} seconds

## Cost Breakdown by Dataset Category
"""
    
    for category, row in throughput_summary.iterrows():
        cost = row['total_cost']
        summary_text += f"- **{category}**: ${cost:.4f}\n"
    
    summary_text += f"""
## Throughput Summary
"""
    
    for category, row in throughput_summary.iterrows():
        thinker_tps = row['thinker_tokens_per_sec']
        orchestrator_tps = row['orchestrator_tokens_per_sec']
        summary_text += f"- **{category}**: Thinker {thinker_tps:.1f} tokens/sec, Orchestrator {orchestrator_tps:.1f} tokens/sec\n"
    
    with open(os.path.join(output_dir, 'cost_summary.md'), 'w') as f:
        f.write(summary_text)

def create_metrics_plot(all_data, output_dir):
    """Create evaluation metrics plot by turn number, grouped by number of thinkers"""
    
    # Collect all turn metrics with num_thinkers
    all_turn_metrics = []
    for item in all_data:
        num_thinkers = get_num_thinkers(item['group_traces'])
        turn_metrics = extract_metrics_by_turn(item['judge_data'])
        for turn_metric in turn_metrics:
            turn_metric['dataset_name'] = item['dataset_name']
            turn_metric['num_thinkers'] = num_thinkers
            all_turn_metrics.append(turn_metric)
    
    if not all_turn_metrics:
        print("No turn metrics found")
        return
    
    metrics_df = pd.DataFrame(all_turn_metrics)
    
    # Group by number of thinkers
    thinker_counts = sorted(metrics_df['num_thinkers'].unique())
    print(f"Found data with thinker counts: {thinker_counts}")
    
    # Create separate plots for each thinker count
    for num_thinkers in thinker_counts:
        if num_thinkers == 0:
            continue
            
        thinker_df = metrics_df[metrics_df['num_thinkers'] == num_thinkers]
        _create_metrics_plot_for_group(thinker_df, output_dir, num_thinkers)

def _create_metrics_plot_for_group(metrics_df, output_dir, num_thinkers):
    """Create evaluation metrics plot for a specific number of thinkers"""
    
    # Calculate average metrics by turn
    metric_columns = ['judge_golden_score', 'judge_ref_score', 'judge_collaborative', 
                     'judge_referenceness', 'judge_repetition', 'judge_inner_voice_adherence']
    
    available_metrics = [col for col in metric_columns if col in metrics_df.columns]
    
    if not available_metrics:
        print("No judge metrics found in data")
        return
    
    # Group by turn and calculate means (ignoring None values)
    turn_averages = metrics_df.groupby('turn')[available_metrics].agg(lambda x: x.dropna().mean() if x.dropna().any() else None).reset_index()
    
    # Create 4 subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Subplot 1: Golden Score and Ref Score
    for metric in ['judge_golden_score', 'judge_ref_score']:
        if metric in available_metrics:
            valid_data = turn_averages[['turn', metric]].dropna()
            if not valid_data.empty:
                ax1.plot(valid_data['turn'], valid_data[metric], 
                        marker='o', label=metric.replace('judge_', '').replace('_', ' ').title(), linewidth=2)
    ax1.set_xlabel('Turn Number')
    ax1.set_ylabel('Average Score')
    ax1.set_title('Golden Score and Reference Score')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Collaborative and Referenceness
    for metric in ['judge_collaborative', 'judge_referenceness']:
        if metric in available_metrics:
            valid_data = turn_averages[['turn', metric]].dropna()
            if not valid_data.empty:
                ax2.plot(valid_data['turn'], valid_data[metric], 
                        marker='o', label=metric.replace('judge_', '').replace('_', ' ').title(), linewidth=2)
    ax2.set_xlabel('Turn Number')
    ax2.set_ylabel('Average Score')
    ax2.set_title('Collaborative and Referenceness')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Subplot 3: Repetition
    for metric in ['judge_repetition']:
        if metric in available_metrics:
            valid_data = turn_averages[['turn', metric]].dropna()
            if not valid_data.empty:
                ax3.plot(valid_data['turn'], valid_data[metric], 
                        marker='o', label=metric.replace('judge_', '').replace('_', ' ').title(), linewidth=2)
    ax3.set_xlabel('Turn Number')
    ax3.set_ylabel('Average Score')
    ax3.set_title('Repetition')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Subplot 4: Adherence
    for metric in ['judge_inner_voice_adherence']:
        if metric in available_metrics:
            valid_data = turn_averages[['turn', metric]].dropna()
            if not valid_data.empty:
                ax4.plot(valid_data['turn'], valid_data[metric], 
                        marker='o', label=metric.replace('judge_', '').replace('_', ' ').title(), linewidth=2)
    ax4.set_xlabel('Turn Number')
    ax4.set_ylabel('Average Score')
    ax4.set_title('Inner Voice Adherence')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Add overall title with thinker count
    fig.suptitle(f'Evaluation Metrics by Turn ({num_thinkers} Thinkers)', fontsize=16, y=1.00)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'metrics_by_turn_{num_thinkers}thinkers.png'), dpi=300, bbox_inches='tight')
    plt.close()

def extract_turn_metrics_with_granularity(all_data):
    """Extract turn metrics at both data sample and thinker level granularity"""
    
    sample_level_metrics = []
    thinker_level_metrics = []
    
    for item in all_data:
        dataset_name = item['dataset_name']
        judge_data = item['judge_data']
        num_thinkers = get_num_thinkers(item['group_traces'])
        
        if not judge_data:
            continue
            
        # Get the structure: thinker_id -> [turn0_score, turn1_score, ...]
        sample_metric = next(iter(judge_data.values()))
        if not isinstance(sample_metric, dict):
            continue
            
        # Find the maximum number of turns across all thinkers
        max_turns = 0
        for thinker_scores in sample_metric.values():
            if isinstance(thinker_scores, list):
                max_turns = max(max_turns, len(thinker_scores))
        
        # Process each turn
        for turn_idx in range(max_turns):
            turn_number = turn_idx + 1
            
            # Collect thinker-level data for this turn
            thinker_turn_data = []
            
            for metric_name, metric_data in judge_data.items():
                if isinstance(metric_data, dict):
                    for thinker_id, thinker_scores in metric_data.items():
                        if isinstance(thinker_scores, list) and turn_idx < len(thinker_scores):
                            score = thinker_scores[turn_idx]
                            if score is not None:
                                # Handle binary metrics (judge_golden_score, judge_ref_score)
                                if metric_name in ['judge_golden_score', 'judge_ref_score']:
                                    if score not in [0, 1] and not (score < 0):  # Negative values are expected debug indicators
                                        print(f"WARNING: {metric_name} has non-binary value {score} for thinker {thinker_id} at turn {turn_number}. Clipping to [0, 1].")
                                    clipped_score = min(max(score, 0), 1)
                                # Handle continuous metrics (judge_collaborative, judge_referenceness, judge_repetition)
                                else:
                                    if score < 0:
                                        print(f"WARNING: {metric_name} has negative value {score} for thinker {thinker_id} at turn {turn_number}. Clipping to 0.")
                                    clipped_score = max(score, 0)  # Only clip negative values, no upper bound
                                
                                # Find or create thinker record
                                thinker_record = None
                                for record in thinker_turn_data:
                                    if record['thinker_id'] == thinker_id:
                                        thinker_record = record
                                        break
                                
                                if thinker_record is None:
                                    thinker_record = {
                                        'dataset_name': dataset_name,
                                        'turn': turn_number,
                                        'thinker_id': thinker_id,
                                        'num_thinkers': num_thinkers
                                    }
                                    thinker_turn_data.append(thinker_record)
                                
                                thinker_record[metric_name] = clipped_score
            
            # Add thinker-level records
            for record in thinker_turn_data:
                # Only add if it has meaningful evaluation data
                if any(record.get(key) is not None for key in ['judge_golden_score', 'judge_collaborative', 'judge_referenceness', 'judge_repetition']):
                    thinker_level_metrics.append(record)
            
            # Create sample-level aggregation for this turn
            if thinker_turn_data:
                sample_record = {
                    'dataset_name': dataset_name,
                    'turn': turn_number,
                    'num_thinkers': num_thinkers
                }
                
                for metric_name in ['judge_golden_score', 'judge_ref_score', 'judge_collaborative', 'judge_referenceness', 'judge_repetition']:
                    turn_scores = []
                    for record in thinker_turn_data:
                        if metric_name in record and record[metric_name] is not None:
                            turn_scores.append(record[metric_name])
                    
                    if turn_scores:
                        if metric_name == 'judge_golden_score':
                            # For golden score at sample level: 1 if ANY thinker got it right, 0 otherwise
                            sample_record[metric_name] = 1 if max(turn_scores) == 1 else 0
                        else:
                            # For other metrics: average across thinkers
                            sample_record[metric_name] = sum(turn_scores) / len(turn_scores)
                
                # Only add if it has meaningful evaluation data
                if any(sample_record.get(key) is not None for key in ['judge_golden_score', 'judge_collaborative', 'judge_referenceness', 'judge_repetition']):
                    sample_level_metrics.append(sample_record)
    
    return sample_level_metrics, thinker_level_metrics

def create_correlation_by_turn(all_data, output_dir):
    """Create correlation analysis plots organized by turn with both granularities, grouped by number of thinkers"""
    
    sample_metrics, thinker_metrics = extract_turn_metrics_with_granularity(all_data)
    
    if not sample_metrics and not thinker_metrics:
        print("No turn metrics found for correlation analysis")
        return
    
    # Convert to DataFrames
    sample_df = pd.DataFrame(sample_metrics) if sample_metrics else pd.DataFrame()
    thinker_df = pd.DataFrame(thinker_metrics) if thinker_metrics else pd.DataFrame()
    
    # Group by number of thinkers
    for granularity, df in [('Sample Level', sample_df), ('Thinker Level', thinker_df)]:
        if df.empty or 'num_thinkers' not in df.columns:
            continue
        
        thinker_counts = sorted(df['num_thinkers'].unique())
        print(f"Creating correlation plots for {granularity} with thinker counts: {thinker_counts}")
        
        for num_thinkers in thinker_counts:
            if num_thinkers == 0:
                continue
            
            thinker_df_filtered = df[df['num_thinkers'] == num_thinkers]
            _create_correlation_by_turn_for_group(thinker_df_filtered, output_dir, granularity, num_thinkers)

def _create_correlation_by_turn_for_group(df, output_dir, granularity, num_thinkers):
    """Create correlation analysis plots for a specific number of thinkers"""
    
    # Check required columns
    required_cols = ['judge_referenceness', 'judge_repetition', 'judge_collaborative', 'judge_golden_score']
    
    # Define the metric pairs for each row (removed adherence comparisons)
    metric_pairs = [
        ('judge_referenceness', 'judge_collaborative', 'Referenceness vs Collaborative'),
        ('judge_referenceness', 'judge_repetition', 'Referenceness vs Repetition'),
        ('judge_collaborative', 'judge_repetition', 'Collaborative vs Repetition')
    ]
    
    if df.empty:
        return
        
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Missing required columns for {granularity} ({num_thinkers} thinkers): {missing_cols}")
        return
    
    # Get unique turns that have data
    turns_with_data = sorted(df['turn'].unique())
    num_turns = len(turns_with_data)
    
    if num_turns == 0:
        return
    
    # Create subplot grid: 3 rows (metric pairs) x num_turns columns (turns)
    fig, axes = plt.subplots(3, num_turns, figsize=(4*num_turns, 12))
    
    # If only one turn, make axes 2D
    if num_turns == 1:
        axes = axes.reshape(-1, 1)
    elif len(metric_pairs) == 1:
        axes = axes.reshape(1, -1)
    
    for col_idx, turn in enumerate(turns_with_data):
        # Filter data for this turn
        turn_data = df[df['turn'] == turn].copy()
        
        if turn_data.empty:
            continue
            
        # Create color mapping for correctness
        turn_data['is_correct'] = turn_data['judge_golden_score'] == 1
        
        for row_idx, (x_metric, y_metric, title_prefix) in enumerate(metric_pairs):
            ax = axes[row_idx, col_idx] if num_turns > 1 else axes[row_idx]
            
            # Filter out rows where either metric is None
            valid_data = turn_data.dropna(subset=[x_metric, y_metric])
            
            if not valid_data.empty:
                colors = valid_data['is_correct'].map({True: 'blue', False: 'red'})
                ax.scatter(valid_data[x_metric], valid_data[y_metric], 
                          c=colors, alpha=0.6, s=60)
            
            ax.set_xlabel(x_metric.replace('judge_', '').replace('_', ' ').title())
            ax.set_ylabel(y_metric.replace('judge_', '').replace('_', ' ').title())
            ax.set_title(f'Turn {turn}')
            ax.grid(True, alpha=0.3)
            
            # Set appropriate axis limits (don't limit, but start from 0)
            if not valid_data.empty:
                x_min, x_max = valid_data[x_metric].min(), valid_data[x_metric].max()
                y_min, y_max = valid_data[y_metric].min(), valid_data[y_metric].max()
                
                ax.set_xlim(min(0, x_min) - 0.05 * abs(x_max - x_min) if x_max != x_min else -0.1, 
                           x_max + 0.05 * abs(x_max - x_min) if x_max != x_min else 1.1)
                ax.set_ylim(min(0, y_min) - 0.05 * abs(y_max - y_min) if y_max != y_min else -0.1, 
                           y_max + 0.05 * abs(y_max - y_min) if y_max != y_min else 1.1)
    
    # Add row labels on the left
    for row_idx, (_, _, title_prefix) in enumerate(metric_pairs):
        left_ax = axes[row_idx, 0] if num_turns > 1 else axes[row_idx]
        left_ax.set_ylabel(f'{title_prefix}\n{left_ax.get_ylabel()}', 
                           fontsize=12, fontweight='bold')
    
    # Add overall title and legend
    fig.suptitle(f'Metric Correlations by Turn - {granularity} ({num_thinkers} Thinkers)', fontsize=16, fontweight='bold')
    
    # Add color legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', label='Correct (Golden Score = 1)'),
                      Patch(facecolor='red', label='Incorrect (Golden Score = 0)')]
    
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=2)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    # Save with different filenames for different granularities and thinker counts
    filename = f'correlation_by_turn_{granularity.lower().replace(" ", "_")}_{num_thinkers}thinkers.png'
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

def create_thinker_accuracy_by_round(all_data, output_dir):
    """Create accuracy plots by round for different thresholds of correct thinkers"""
    
    # Define k values for different numbers of thinkers
    k_values_by_thinkers = {
        "4": [1, 2, 3, 4],
        "8": [1, 2, 4, 8],
        "16": [1, 2, 4, 8, 16],
        "32": [1, 2, 4, 8, 16, 32],
        "64": [1, 2, 4, 8, 16, 32, 64]
    }
    
    # Extract thinker-level data for each turn
    thinker_metrics = []
    
    for item in all_data:
        dataset_name = item['dataset_name']
        dataset_category = group_dataset_by_category(dataset_name)
        judge_data = item['judge_data']
        num_thinkers = get_num_thinkers(item['group_traces'])
        
        if not judge_data or 'judge_golden_score' not in judge_data:
            continue
            
        # Get the structure: thinker_id -> [turn0_score, turn1_score, ...]
        golden_scores = judge_data['judge_golden_score']
        if not isinstance(golden_scores, dict):
            continue
            
        # Find the maximum number of turns across all thinkers
        max_turns = 0
        for thinker_scores in golden_scores.values():
            if isinstance(thinker_scores, list):
                max_turns = max(max_turns, len(thinker_scores))
        
        # Process each turn
        for turn_idx in range(max_turns):
            turn_number = turn_idx + 1
            
            # Collect correctness for each thinker at this turn
            for thinker_id, thinker_scores in golden_scores.items():
                if isinstance(thinker_scores, list) and turn_idx < len(thinker_scores):
                    score = thinker_scores[turn_idx]
                    if score is not None:
                        # Warn if judge_golden_score has non-binary value (0 or 1)
                        if score not in [0, 1] and not (score < 0):  # Negative values are expected debug indicators
                            print(f"WARNING: judge_golden_score has non-binary value {score} for thinker {thinker_id} at turn {turn_number} in {dataset_name}. Clipping to [0, 1].")
                        # Clip binary score to [0, 1] range (negative values are debugging indicators)
                        clipped_score = min(max(score, 0), 1)
                        thinker_metrics.append({
                            'dataset_name': dataset_name,
                            'dataset_category': dataset_category,
                            'turn': turn_number,
                            'thinker_id': thinker_id,
                            'is_correct': clipped_score == 1,
                            'num_thinkers': num_thinkers
                        })
    
    if not thinker_metrics:
        print("No thinker accuracy data found")
        return
    
    thinker_df = pd.DataFrame(thinker_metrics)
    print(thinker_df.head(10))
    
    # Group by number of thinkers
    thinker_counts = sorted(thinker_df['num_thinkers'].unique())
    print(f"Creating thinker accuracy plots for thinker counts: {thinker_counts}")
    
    for num_thinkers in thinker_counts:
        if num_thinkers == 0:
            continue
        
        num_thinkers_df = thinker_df[thinker_df['num_thinkers'] == num_thinkers]
        _create_thinker_accuracy_by_round_for_group(num_thinkers_df, output_dir, num_thinkers, k_values_by_thinkers)

def _create_thinker_accuracy_by_round_for_group(thinker_df, output_dir, num_thinkers, k_values_by_thinkers):
    """Create accuracy plots by round for a specific number of thinkers"""
    
    # Get unique dataset categories and turns
    dataset_categories = sorted(thinker_df['dataset_category'].unique())
    turns = sorted(thinker_df['turn'].unique())
    
    # Calculate accuracy for different thresholds of correct thinkers
    # For each dataset category, turn, and threshold k
    accuracy_data = []
    
    for category in dataset_categories:
        category_data = thinker_df[thinker_df['dataset_category'] == category]
        
        for turn in turns:
            turn_data = category_data[category_data['turn'] == turn]
            
            if turn_data.empty:
                continue
                
            # Group by sample (dataset_name) to count correct thinkers per sample
            sample_correctness = turn_data.groupby('dataset_name')['is_correct'].sum()
            total_thinkers_per_sample = turn_data.groupby('dataset_name').size()
            
            # Calculate accuracy for different thresholds
            max_thinkers = max(total_thinkers_per_sample)
            
            # Get k values from dictionary, or use default if not found
            k_values = k_values_by_thinkers.get(str(max_thinkers), [1, 2, 4, 8, 16, 32, 64][:max_thinkers])
            
            for k in k_values:
                # Count samples where at least k thinkers are correct
                samples_with_k_correct = (sample_correctness >= k).sum()
                total_samples = len(sample_correctness)
                accuracy = samples_with_k_correct / total_samples if total_samples > 0 else 0
                
                accuracy_data.append({
                    'dataset_category': category,
                    'turn': turn,
                    'threshold_k': k,
                    'accuracy': accuracy,
                    'total_samples': total_samples
                })
    
    if not accuracy_data:
        print("No accuracy data calculated")
        return
    
    accuracy_df = pd.DataFrame(accuracy_data)
    print(accuracy_df.head(10))
    
    # Create the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Plot for each dataset category
    for idx, category in enumerate(dataset_categories):
        if idx >= 4:  # Limit to 4 subplots
            break
            
        ax = axes[idx]
        category_data = accuracy_df[accuracy_df['dataset_category'] == category]
        
        if category_data.empty:
            continue
            
        # Plot lines for different thresholds
        for k in sorted(category_data['threshold_k'].unique()):
            k_data = category_data[category_data['threshold_k'] == k]
            if not k_data.empty:
                ax.plot(k_data['turn'], k_data['accuracy'], 
                       marker='o', linewidth=2, label=f'At least {k} thinker correct')
        
        ax.set_xlabel('Round')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'{category}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        # Set x-axis to show all turns
        if not category_data.empty:
            ax.set_xticks(sorted(category_data['turn'].unique()))
    
    # Hide unused subplots
    for idx in range(len(dataset_categories), 4):
        axes[idx].set_visible(False)
    
    # Add overall title with thinker count
    fig.suptitle(f'Thinker Accuracy by Round ({num_thinkers} Thinkers)', fontsize=16, y=0.995)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'thinker_accuracy_by_round_{num_thinkers}thinkers.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create an "All Datasets" combined plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Calculate overall accuracy across all datasets
    all_accuracy_data = []
    for turn in turns:
        turn_data = thinker_df[thinker_df['turn'] == turn]
        
        if turn_data.empty:
            continue
            
        # Group by sample to count correct thinkers per sample
        sample_correctness = turn_data.groupby('dataset_name')['is_correct'].sum()
        total_thinkers_per_sample = turn_data.groupby('dataset_name').size()
        
        # Calculate accuracy for different thresholds
        max_thinkers = max(total_thinkers_per_sample)
        
        # Get k values from dictionary, or use default if not found
        k_values = k_values_by_thinkers.get(str(max_thinkers), [1, 2, 4, 8, 16, 32, 64][:max_thinkers])
        
        for k in k_values:
            samples_with_k_correct = (sample_correctness >= k).sum()
            total_samples = len(sample_correctness)
            accuracy = samples_with_k_correct / total_samples if total_samples > 0 else 0
            
            all_accuracy_data.append({
                'turn': turn,
                'threshold_k': k,
                'accuracy': accuracy
            })
    
    all_accuracy_df = pd.DataFrame(all_accuracy_data)
    
    # Plot lines for different thresholds
    for k in sorted(all_accuracy_df['threshold_k'].unique()):
        k_data = all_accuracy_df[all_accuracy_df['threshold_k'] == k]
        if not k_data.empty:
            ax.plot(k_data['turn'], k_data['accuracy'], 
                   marker='o', linewidth=2, label=f'At least {k} thinker correct')
    
    ax.set_xlabel('Round')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'Thinker Accuracy by Round - All Datasets Combined ({num_thinkers} Thinkers)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    if not all_accuracy_df.empty:
        ax.set_xticks(sorted(all_accuracy_df['turn'].unique()))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'thinker_accuracy_by_round_all_datasets_{num_thinkers}thinkers.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save detailed accuracy data
    accuracy_df.to_csv(os.path.join(output_dir, f'thinker_accuracy_by_round_{num_thinkers}thinkers.csv'), index=False)
    all_accuracy_df.to_csv(os.path.join(output_dir, f'thinker_accuracy_by_round_all_datasets_{num_thinkers}thinkers.csv'), index=False)

def main():
    parser = argparse.ArgumentParser(description='Analyze group think experiment data')
    parser.add_argument('input_path', 
                       help='Path to input data: directory with few_words_summary.json files (raw format) or group_think_data.jsonl file (gt_data format)')
    parser.add_argument('--output_dir', '-o',
                       help='Output directory for analysis results (default: <input_path>/analysis)')
    parser.add_argument('--data_format', choices=['raw', 'gt_data'], default='raw',
                       help='Data format: raw (few_words_summary.json files) or gt_data (group_think_data.jsonl file)')
    
    args = parser.parse_args()
    
    # Set up paths
    input_path = os.path.abspath(args.input_path)
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        if args.data_format == 'raw':
            # For raw format, input_path is a directory, so create analysis directory in parent
            output_dir = os.path.join(os.path.dirname(input_path), 'analysis')
        else:  # gt_data format
            # For gt_data format, input_path is a file, so create analysis directory next to it
            output_dir = os.path.join(os.path.dirname(input_path), 'analysis')
    
    # Validate input path
    if not os.path.exists(input_path):
        print(f"Error: Input path '{input_path}' does not exist")
        return 1
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Analyzing data from: {input_path}")
    print(f"Data format: {args.data_format}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Load data based on format
    if args.data_format == 'raw':
        print("Finding summary files...")
        summary_files = find_summary_files(input_path)
        print(f"Found {len(summary_files)} summary files")
        
        if not summary_files:
            print("No few_words_summary.json files found in the specified directory")
            return 1
        
        print("Extracting data from raw format...")
        all_data = []
        for file_path in summary_files:
            try:
                data = extract_data_from_summary(file_path)
                all_data.append(data)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
        
        print(f"Successfully processed {len(all_data)} files")
        
    else:  # gt_data format
        print("Loading gt_data file...")
        try:
            gt_data_items = load_gt_data_file(input_path)
            print(f"Found {len(gt_data_items)} data items")
            
            if not gt_data_items:
                print("No valid data items found in the gt_data file")
                return 1
            
            print("Extracting data from gt_data format...")
            all_data = []
            for item in gt_data_items:
                try:
                    data = extract_data_from_gt_item(item)
                    all_data.append(data)
                except Exception as e:
                    print(f"Error processing gt_data item: {e}")
            
            print(f"Successfully processed {len(all_data)} items")
            
        except Exception as e:
            print(f"Error loading gt_data file: {e}")
            return 1
    
    if not all_data:
        print("No valid data files were processed")
        return 1
    
    # Only create cost analysis if we have cost data (raw format)
    has_cost_data = any(item.get('costs') for item in all_data)
    if has_cost_data:
        print("Creating cost analysis...")
        create_cost_analysis(all_data, output_dir)
    else:
        print("Skipping cost analysis (no cost data available)")
    
    print("Creating metrics plot...")
    create_metrics_plot(all_data, output_dir)
    
    # print("Creating correlation analysis by turn...")
    # create_correlation_by_turn(all_data, output_dir)
    
    print("Creating thinker accuracy by round analysis...")
    create_thinker_accuracy_by_round(all_data, output_dir)
    
    print(f"Analysis complete! Results saved to {output_dir}")
    return 0

if __name__ == "__main__":
    exit(main())
