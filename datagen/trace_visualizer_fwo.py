import os
import json
import yaml
import gradio as gr
from typing import Dict, List, Optional, Set, Tuple
from pathlib import Path
import argparse
import re
import html

# Import from the existing codebase
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
sys.path.append(str(Path(__file__).parent / 'exp' / '250704_fwo_tuning'))

from src.data.chat import Message
from thinking_about_thinking_prompts import thinking_about_thinking_prompts_v3

class TraceVisualizer:
    def __init__(self, trace_folder: str):
        self.trace_folder = Path(trace_folder)
        self.datasets = self._load_datasets()
        self._set_active_dataset(next(iter(self.datasets), None))
        self.summary_data = self._load_summary_json()

    def reload_datasets(self, new_folder: str = None) -> None:
        if new_folder:
            self.trace_folder = Path(new_folder)
        self.datasets = self._load_datasets()
        self._set_active_dataset(next(iter(self.datasets), None))

    def _load_datasets(self) -> Dict[str, List[Message]]:
        datasets = {}
        for jsonl_file in self.trace_folder.rglob("*.jsonl"):
            # Use the relative path (excluding extension) as the dataset name for uniqueness
            dataset_name = str(jsonl_file.relative_to(self.trace_folder).with_suffix(''))
            messages = []
            with open(jsonl_file, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    messages.append(Message(**data))
            datasets[dataset_name] = messages
        return datasets

    def _load_summary_json(self):
        # Try to find a few_words_summary.json in the trace folder or subfolders
        path_to_dataset = '/'.join(self.active_dataset.split('/')[:-1])
        path = f"{self.trace_folder}/{path_to_dataset}/few_words_summary.json"
        # print(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _set_active_dataset(self, dataset_name: Optional[str]):
        self.active_dataset = dataset_name
        # print(self.trace_folder, self.active_dataset)
        self.messages = self.datasets[dataset_name] if dataset_name else []
        self.thinker_roles = self._extract_thinker_roles()
        self.timesteps = self._extract_timesteps()
        # Reload summary data for the new dataset
        self.summary_data = self._load_summary_json()

    def set_active_dataset(self, dataset_name: str):
        self._set_active_dataset(dataset_name)

    def _extract_thinker_roles(self) -> List[str]:
        roles = set()
        for msg in self.messages:
            for field in [msg.role, msg.recipient]:
                if field and field.startswith("thinker_"):
                    base = field.split("_")
                    if len(base) >= 2 and base[1].isdigit():
                        roles.add(f"thinker_{base[1]}")
        return sorted(list(roles), key=lambda x: int(x.split('_')[1]))

    def _extract_timesteps(self) -> List[int]:
        timesteps = set(msg.timestep for msg in self.messages if msg.timestep is not None)
        return sorted(list(timesteps))

    def get_available_datasets(self) -> List[str]:
        return list(self.datasets.keys())

    def get_available_timesteps(self) -> List[int]:
        return self.timesteps

    def get_available_stages(self, timestep: Optional[int] = None) -> List[str]:
        # Return orchestrator stages and thinker_X for each thinker
        stages = []
        
        # Check what stages are available at the specific timestep
        if timestep is not None:
            # Check for orchestrator stages at this timestep
            if any(msg.role == "orchestrator_chop" and msg.timestep == timestep for msg in self.messages):
                stages.append("orchestrator_chop")
            if any(msg.role == "orchestrator_select" and msg.timestep == timestep for msg in self.messages):
                stages.append("orchestrator_select")
            if any(msg.role == "orchestrator_select_initial" and msg.timestep == timestep for msg in self.messages):
                stages.append("orchestrator_select_initial")
            # Add thinker_ans_gen and orchestrator_turn_ans_eval stages
            if any(msg.role == "thinker_ans_gen" and msg.timestep == timestep for msg in self.messages):
                stages.append("thinker_ans_gen")
            if any(msg.role == "orchestrator_turn_ans_eval" and msg.timestep == timestep for msg in self.messages):
                stages.append("orchestrator_turn_ans_eval")
            
            # Check for thinker stages at this timestep
            for i, role in enumerate(self.thinker_roles, 1):
                if any(msg.role.startswith(f"thinker_{i}") and msg.timestep == timestep for msg in self.messages):
                    stages.append(f"thinker_{i}")
        else:
            # Fallback to original behavior - return all possible stages
            stages = ["orchestrator_chop", "orchestrator_select", "thinker_ans_gen", "orchestrator_turn_ans_eval"]
            
            # Check if orchestrator_select_initial exists in the messages
            has_initial_select = any(
                msg.role == "orchestrator_select_initial" or msg.recipient == "orchestrator_select_initial"
                for msg in self.messages
            )
            if has_initial_select:
                stages.append("orchestrator_select_initial")
                
            for i, role in enumerate(self.thinker_roles, 1):
                stages.append(f"thinker_{i}")
        
        return stages

    def get_thinker_steps(self, timestep: Optional[int] = None) -> List[str]:
        steps = []
        
        # Check what thinker steps are available at the specific timestep
        if timestep is not None:
            # Check for regular thinker steps at this timestep
            if any(msg.role.endswith("_gen") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_gen")
            if any(msg.role.endswith("_adapt") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_adapt")
            if any(msg.role.endswith("_impl") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_impl")
            if any(msg.role.endswith("_orche_judge") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_orche_judge")
            
            # Check for initial thinker steps at this timestep
            if any(msg.role.endswith("_initial_adapt") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_initial_adapt")
            if any(msg.role.endswith("_initial_impl") and msg.timestep == timestep for msg in self.messages):
                steps.append("thinker_initial_impl")
        else:
            # Fallback to original behavior - return all possible steps
            steps = ["thinker_gen", "thinker_adapt", "thinker_impl", "thinker_orche_judge"]
            
            # Check if initial thinker steps exist in the messages
            has_initial_adapt = any(
                msg.role.endswith("_initial_adapt") or msg.recipient.endswith("_initial_adapt")
                for msg in self.messages
            )
            has_initial_impl = any(
                msg.role.endswith("_initial_impl") or msg.recipient.endswith("_initial_impl")
                for msg in self.messages
            )
            
            if has_initial_adapt:
                steps.append("thinker_initial_adapt")
            if has_initial_impl:
                steps.append("thinker_initial_impl")
        
        return steps

    def _find_message(self, role: str, recipient: str, timestep: int) -> Optional[Message]:
        for msg in self.messages:
            if msg.role == role and msg.recipient == recipient and msg.timestep == timestep:
                return msg
        return None

    def get_prompt_and_output(self, stage: str, timestep: int, thinker_step: Optional[str] = None) -> Tuple[str, str]:
        # stage: orchestrator_chop, orchestrator_select, orchestrator_select_initial, thinker_1, ...
        if stage == "orchestrator_chop":
            prompt_msg = self._find_message("user", "orchestrator_chop", timestep)
            output_msg = self._find_message("orchestrator_chop", "all", timestep)
        elif stage == "orchestrator_turn_ans_eval":
            prompt_msg = self._find_message("user", "orchestrator_turn_ans_eval", timestep)
            output_msg = self._find_message("orchestrator_turn_ans_eval", "all", timestep)
        elif stage == "orchestrator_select":
            prompt_msg = self._find_message("user", "orchestrator_select", timestep)
            output_msg = self._find_message("orchestrator_select", "all", timestep)
        elif stage == "thinker_ans_gen":
            # Add thinker answer generation and orchestrator evaluation
            prompt_msg = self._find_message("user", "thinker_ans_gen", timestep)
            thinker_ans_msg = self._find_message("thinker_ans_gen", "all", timestep)
            orche_eval_msg = self._find_message("orchestrator_turn_ans_eval", "all", timestep)
            output_msg = None
            if thinker_ans_msg:
                content=(f"{'-'*20}\nSynthesized Final Answer:\n{'-'*20}\n\n"
                         f"{thinker_ans_msg.content}\n\n"
                         f"\n{'-'*20}\nOrchestrator Evaluation:\n{'-'*20}\n\n"
                         f"{orche_eval_msg.content if orche_eval_msg else 'Not available'}"
                )
                output_msg = Message(
                    role=thinker_ans_msg.role,
                    recipient=thinker_ans_msg.recipient,
                    timestep=thinker_ans_msg.timestep,
                    content=content,
                    reasoning=thinker_ans_msg.reasoning,
                    in_tokens=thinker_ans_msg.in_tokens,
                    out_tokens=thinker_ans_msg.out_tokens,
                    cost=thinker_ans_msg.cost,
                    time_taken=thinker_ans_msg.time_taken
                )
        elif stage == "orchestrator_select_initial":
            prompt_msg = self._find_message("user", "orchestrator_select_initial", timestep)
            output_msg = self._find_message("orchestrator_select_initial", "all", timestep)
        elif stage.startswith("thinker_"):
            # Extract thinker index
            try:
                thinker_idx = int(stage.split("_")[1])
            except Exception:
                return "Invalid thinker index", ""
            if not thinker_step:
                thinker_step = "thinker_gen"
            # Handle orche_judge step specially
            if thinker_step == "thinker_orche_judge":
                role = f"thinker_{thinker_idx}_orche_judge"
            elif thinker_step == "thinker_initial_adapt":
                role = f"thinker_{thinker_idx}_initial_adapt"
            elif thinker_step == "thinker_initial_impl":
                role = f"thinker_{thinker_idx}_initial_impl"
            else:
                role = f"thinker_{thinker_idx}_{thinker_step.split('_')[1]}"
            prompt_msg = self._find_message("user", role, timestep)
            output_msg = self._find_message(role, "all", timestep)
        else:
            return "Invalid stage", ""
        prompt = self._format_prompt_section(self._format_trace(prompt_msg), "user") if prompt_msg else "Prompt not found"
        output = self._format_prompt_section(self._format_trace(output_msg), output_msg.role if output_msg else "unknown") if output_msg else "Output not found"
        return prompt, output

    def get_progression_data(self) -> Tuple[List[Dict], List[Dict]]:
        """Extract chop choices and thinking prompt ID progression from summary JSON."""
        if not self.summary_data:
            return [], []
            
        chop_progression = []
        thinking_progression = []
        
        # Get chop points from summary data
        chop_points = self.summary_data.get("chop_points")
        if chop_points:
            for i, cp in enumerate(chop_points):
                chop_progression.append({
                    "timestep": i,
                    "choice": cp,
                    "raw_response": None
                })
                
        # Get thinking prompt IDs from summary data
        tat_ids = self.summary_data.get("tat_ids")
        if tat_ids and isinstance(tat_ids, dict):
            # Find number of rounds and thinkers
            num_rounds = max(len(v) for v in tat_ids.values())
            num_thinkers = len(tat_ids)
            
            # Build thinking progression per timestep
            for i in range(num_rounds):
                ids = [tat_ids[str(t)][i] if i < len(tat_ids[str(t)]) else None
                      for t in range(num_thinkers)]
                thinking_progression.append({
                    "timestep": i,
                    "prompt_ids": ids,
                    "raw_response": None
                })
                
        return chop_progression, thinking_progression

    def _format_trace(self, message: Optional[Message]) -> str:
        if not message:
            return ""
        # Escape all fields that may contain XML-like tags
        content = html.escape(message.content)
        reasoning = html.escape(message.reasoning)
        return f"""
--------
Role: {message.role}
Recipient: {message.recipient}
Timestep: {message.timestep}
--------
Content: \n\n{content}\n\n
--------
Reasoning: {reasoning}
--------
Tokens (in/out): {message.in_tokens}/{message.out_tokens}
Cost: ${message.cost:.6f}
Time taken: {message.time_taken:.2f}s
"""

    def _format_prompt_section(self, section: str, role: str) -> str:
        """Format a prompt section with appropriate styling."""
        colors = {
            "system": "#F0F8FF",  # AliceBlue
            "user": "#FFE4E1",    # MistyRose
            "orchestrator": "#F0FFF0",  # Honeydew
            "thinker": "#FFF8DC",  # Cornsilk
        }
        
        # Determine the color based on role
        base_role = role.split("_")[0] if "_" in role else role
        color = colors.get(base_role, "#F5F5F5")  # Default light gray
        
        return f"""
<div style="
    background-color: {color};
    border: 2px solid #333;
    border-radius: 5px;
    padding: 10px;
    margin: 5px 0;
    font-family: monospace;
    white-space: pre-wrap;
">
{section}
</div>
"""

    def _format_progression_table(self, chop_progression: List[Dict], thinking_progression: List[Dict], selected_thinker_idx: Optional[int] = None) -> str:
        """Format the progression data as an HTML table, including answer progression."""
        """Format the progression data as an HTML table. Optionally, show TAT prompt texts for a selected thinker."""
        html = """
<div style="
    background-color: #f8f9fa;
    border: 2px solid #dee2e6;
    border-radius: 8px;
    padding: 15px;
    margin: 10px 0;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
">
<h3 style="color: #495057; margin-top: 0;">Algorithm Progression</h3>
"""
        # Chop choices table
        if chop_progression:
            html += """
<div style="margin-bottom: 20px;">
<h4 style="color: #6c757d;">Chop Choices Progression</h4>
<table style="width: 100%; border-collapse: collapse; background-color: white; border-radius: 5px; overflow: hidden;">
<thead>
<tr style="background-color: #e9ecef;">
<th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Timestep</th>
<th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Chop Choice</th>
</tr>
</thead>
<tbody>
"""
            for item in chop_progression:
                html += f"""
<tr>
<td style="padding: 10px; border: 1px solid #dee2e6; font-weight: bold;">{item['timestep']+1}</td>
<td style="padding: 10px; border: 1px solid #dee2e6; background-color: #d4edda; color: #155724; font-weight: bold;">\\box{{{item['choice']}}}</td>
</tr>
"""
            html += "</tbody></table></div>"
        # Thinking prompt IDs table
        if thinking_progression:
            html += """
<div>
<h4 style="color: #6c757d;">Thinking Prompt IDs Progression</h4>
<table style="width: 100%; border-collapse: collapse; background-color: white; border-radius: 5px; overflow: hidden;">
<thead>
<tr style="background-color: #e9ecef;">
<th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Timestep</th>
"""
            # Add thinker columns
            for i in range(len(self.thinker_roles)):
                html += f'<th style="padding: 10px; text-align: center; border: 1px solid #dee2e6;">Thinker {i+1}</th>'
            html += """
</tr>
</thead>
<tbody>
"""
            for item in thinking_progression:
                html += f"""
<tr>
<td style="padding: 10px; border: 1px solid #dee2e6; font-weight: bold;">{item['timestep']}</td>
"""
                # Add thinker prompt IDs
                for prompt_id in item['prompt_ids']:
                    html += f'<td style="padding: 10px; border: 1px solid #dee2e6; text-align: center; background-color: #fff3cd; color: #856404; font-weight: bold;">{prompt_id}</td>'
                html += "</tr>"
            html += "</tbody></table></div>"
        # If a thinker is selected, show their TAT prompt texts from summary JSON if available
        if selected_thinker_idx is not None and self.summary_data and "tat_texts" in self.summary_data:
            thinker_key = str(selected_thinker_idx)
            tat_texts = self.summary_data["tat_texts"].get(thinker_key, [])
            tat_ids = self.summary_data.get("tat_ids", {}).get(thinker_key, [])
            html += """
<div style="margin-top: 30px; padding: 15px; background: #f0f7fa; border-radius: 8px; border: 1px solid #b6d4fe;">
<h4 style="color: #0d6efd;">Selected Thinker's Chosen Thinking-About-Thinking Prompts (from summary)</h4>
<table style="width: 100%; border-collapse: collapse; background-color: #fff; border-radius: 5px; overflow: hidden;">
<thead><tr style="background-color: #e9ecef;"><th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Timestep</th><th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Prompt ID</th><th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Prompt Text</th></tr></thead><tbody>
"""
            for i, text in enumerate(tat_texts):
                pid = tat_ids[i] if i < len(tat_ids) else ""
                html += f'<tr><td style="padding: 10px; border: 1px solid #dee2e6;">{i}</td><td style="padding: 10px; border: 1px solid #dee2e6;">{pid}</td><td style="padding: 10px; border: 1px solid #dee2e6;">{text}</td></tr>'
            html += "</tbody></table></div>"

        # Add answer progression section if available
        if self.summary_data and "group_ans_traces" in self.summary_data and "orche_turn_ans_eval" in self.summary_data:
            ans_traces = self.summary_data["group_ans_traces"]
            eval_traces = self.summary_data["orche_turn_ans_eval"]
            
            if ans_traces or eval_traces:
                html += """
                <div style="margin-top: 30px; padding: 15px; background: #fff3cd; border-radius: 8px; border: 1px solid #ffeeba;">
                <h4 style="color: #856404;">Answer Progression</h4>
                <table style="width: 100%; border-collapse: collapse; background-color: #fff; border-radius: 5px; overflow: hidden;">
                <thead>
                <tr style="background-color: #e9ecef;">
                <th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Round</th>
                <th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Group Answer</th>
                <th style="padding: 10px; text-align: left; border: 1px solid #dee2e6;">Orchestrator Evaluation</th>
                </tr>
                </thead>
                <tbody>
                """
                
                for i in range(max(len(ans_traces), len(eval_traces))):
                    ans = ans_traces[i] if i < len(ans_traces) else "Not available"
                    eval_text = eval_traces[i] if i < len(eval_traces) else "Not available"
                    
                    html += f"""
                    <tr>
                    <td style="padding: 10px; border: 1px solid #dee2e6; font-weight: bold;">{i}</td>
                    <td style="padding: 10px; border: 1px solid #dee2e6; background-color: #e8f4f8;">{ans}</td>
                    <td style="padding: 10px; border: 1px solid #dee2e6; background-color: #f8f9fa;">{eval_text}</td>
                    </tr>
                    """
                
                html += "</tbody></table></div>"

        html += "</div>"
        return html

    def get_selected_thinker_idx(self, stage: str) -> Optional[int]:
        if stage.startswith("thinker_"):
            try:
                return int(stage.split("_")[1]) - 1
            except Exception:
                return None
        return None

def create_interface(trace_folder: str):
    visualizer = TraceVisualizer(trace_folder)
    
    # Variable to store the display mapping
    display_to_key = {}
    
    def build_display_mapping():
        datasets = visualizer.get_available_datasets()
        # Build mapping: display_label -> dataset_key
        dataset_display_map = {key: str(Path(key).parent) for key in datasets}
        # If duplicate display names, append a number
        from collections import Counter, defaultdict
        display_counts = Counter(dataset_display_map.values())
        display_indices = defaultdict(int)
        display_to_key_local = {}
        display_labels = []
        for key, label in dataset_display_map.items():
            if display_counts[label] > 1:
                display_indices[label] += 1
                label = f"{label} [{display_indices[label]}]"
            display_to_key_local[label] = key
            display_labels.append(label)
        return display_labels, display_to_key_local
    
    # Initial setup
    display_labels, display_to_key = build_display_mapping()
    default_dataset_key = visualizer.get_available_datasets()[0] if visualizer.get_available_datasets() else None
    default_display_label = [k for k, v in display_to_key.items() if v == default_dataset_key]
    default_display_label = default_display_label[0] if default_display_label else None
    visualizer.set_active_dataset(default_dataset_key)
    default_timesteps = visualizer.get_available_timesteps()
    default_timestep = default_timesteps[0] if default_timesteps else None
    stages = visualizer.get_available_stages(default_timestep)
    default_stage = stages[0]
    thinker_steps = visualizer.get_thinker_steps(default_timestep)
    default_thinker_step = thinker_steps[0]
    # Add a placeholder for non-thinker stages
    thinker_step_placeholder = ['-']
    initial_prompt, initial_output = visualizer.get_prompt_and_output(default_stage, default_timestep, default_thinker_step)
    # Get initial progression data
    chop_progression, thinking_progression = visualizer.get_progression_data()
    initial_progression = visualizer._format_progression_table(chop_progression, thinking_progression)

    with gr.Blocks(title="Trace Log Visualizer") as interface:
        gr.Markdown("# Trace Log Visualizer")
        
        # Add MathJax support for equation rendering with proper configuration
        gr.HTML("""
        <script type="text/javascript" async
          src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.7/MathJax.js?config=TeX-MML-AM_CHTML">
        </script>
        <script type="text/x-mathjax-config">
          MathJax.Hub.Config({
            tex2jax: {
              inlineMath: [['$', '$'], ['\\\(', '\\\)']],
              displayMath: [['$$', '$$'], ['\\\[', '\\\]']],
              processEscapes: true,
              processEnvironments: true
            },
            "HTML-CSS": {
              availableFonts: ["STIX", "TeX"],
              linebreaks: { automatic: true },
              imageFont: null
            },
            SVG: {
              font: "STIX-Web",
              linebreaks: { automatic: true },
              imageFont: null
            }
          });
        </script>
        """)
        
        with gr.Row(equal_height=True):
            with gr.Column(scale=4):
                folder_input = gr.Textbox(
                    value=trace_folder,
                    label="Trace Folder Path",
                    interactive=True,
                    container=False,
                    min_width=200,
                )
            with gr.Column(scale=1):
                folder_browser = gr.File(
                    label="Browse Folder",
                    file_count="directory",
                    type="filepath",
                    container=False,
                    min_width=100,
                    show_label=False
                )
            with gr.Column(scale=1):
                refresh_btn = gr.Button(
                    "🔄 Refresh Datasets",
                    min_width=100,
                )
        
        with gr.Row():
            dataset_dropdown = gr.Dropdown(
                choices=display_labels,
                value=default_display_label,
                label="Select Dataset"
            )
            timestep_dropdown = gr.Dropdown(
                choices=default_timesteps,
                value=default_timestep,
                label="Select Timestep"
            )
            stage_dropdown = gr.Dropdown(
                choices=stages,
                value=default_stage,
                label="Select Stage"
            )
            # Always show the thinker step dropdown, but use '-' and disable for non-thinker stages
            thinker_step_dropdown = gr.Dropdown(
                choices=thinker_steps if default_stage.startswith("thinker_") else thinker_step_placeholder,
                value=default_thinker_step if default_stage.startswith("thinker_") else '-',
                label="Select Thinker Step",
                interactive=default_stage.startswith("thinker_")
            )
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("## Role Input Prompt")
                prompt_output = gr.HTML(
                    value=initial_prompt
                )
            with gr.Column():
                gr.Markdown("## Role Output")
                trace_output = gr.HTML(
                    value=initial_output
                )

        # Add progression visualization at the bottom
        gr.Markdown("## Algorithm Progression")
        progression_output = gr.HTML(
            value=initial_progression
        )

        def update_folder_path(files):
            if files:
                # Get the directory path from the selected file
                return str(Path(files[0]).parent)
            return None

        def refresh_datasets(folder_path):
            nonlocal display_to_key
            if not folder_path:
                return (
                    gr.Dropdown(choices=[], value=None),
                    gr.Dropdown(choices=[], value=None),
                    gr.Dropdown(choices=[], value=None),
                    gr.Dropdown(choices=['-'], value='-'),
                    "",
                    "",
                    ""
                )
            visualizer.reload_datasets(folder_path)
            
            # Rebuild the display mapping
            display_labels, display_to_key = build_display_mapping()
            
            default_dataset_key = visualizer.get_available_datasets()[0] if visualizer.get_available_datasets() else None
            default_display_label = [k for k, v in display_to_key.items() if v == default_dataset_key]
            default_display_label = default_display_label[0] if default_display_label else None
            visualizer.set_active_dataset(default_dataset_key)
            timesteps = visualizer.get_available_timesteps()
            default_timestep = timesteps[0] if timesteps else None
            stages = visualizer.get_available_stages(default_timestep)
            thinker_steps = visualizer.get_thinker_steps(default_timestep)
            default_stage = stages[0]
            is_thinker = default_stage.startswith("thinker_")
            default_thinker_step = thinker_steps[0] if is_thinker else '-'
            initial_prompt, initial_output = visualizer.get_prompt_and_output(
                default_stage, default_timestep, default_thinker_step
            )
            chop_progression, thinking_progression = visualizer.get_progression_data()
            progression_html = visualizer._format_progression_table(chop_progression, thinking_progression)
            return (
                gr.Dropdown(choices=display_labels, value=default_display_label),
                gr.Dropdown(choices=timesteps, value=default_timestep),
                gr.Dropdown(choices=stages, value=default_stage),
                gr.Dropdown(
                    choices=thinker_steps if is_thinker else thinker_step_placeholder,
                    value=default_thinker_step,
                    interactive=is_thinker
                ),
                initial_prompt,
                initial_output,
                progression_html
            )

        def update_dataset(display_label):
            nonlocal display_to_key
            try:
                if not display_label or display_label not in display_to_key:
                    return (
                        gr.Dropdown(choices=[], value=None),
                        gr.Dropdown(choices=[], value=None),
                        gr.Dropdown(choices=['-'], value='-'),
                        "",
                        "",
                        ""
                    )
                dataset_key = display_to_key[display_label]
                visualizer.set_active_dataset(dataset_key)
                timesteps = visualizer.get_available_timesteps()
                default_timestep = timesteps[0] if timesteps else None
                stages = visualizer.get_available_stages(default_timestep)
                thinker_steps = visualizer.get_thinker_steps(default_timestep)
                default_stage = stages[0]
                is_thinker = default_stage.startswith("thinker_")
                default_thinker_step = thinker_steps[0] if is_thinker else '-'
                chop_progression, thinking_progression = visualizer.get_progression_data()
                progression_html = visualizer._format_progression_table(chop_progression, thinking_progression)
                # Also get prompt and output for the new default selection
                prompt, output = visualizer.get_prompt_and_output(default_stage, default_timestep, default_thinker_step)
                return (
                    gr.Dropdown(choices=timesteps, value=default_timestep),
                    gr.Dropdown(choices=stages, value=default_stage),
                    gr.Dropdown(
                        choices=thinker_steps if is_thinker else thinker_step_placeholder,
                        value=default_thinker_step,
                        interactive=is_thinker
                    ),
                    progression_html,
                    prompt,
                    output
                )
            except Exception as e:
                print(f"Error updating dataset: {e}")
                return (
                    gr.Dropdown(choices=[], value=None),
                    gr.Dropdown(choices=[], value=None),
                    gr.Dropdown(choices=['-'], value='-'),
                    "",
                    "",
                    f"Error loading dataset: {str(e)}"
                )

        def update_stage(stage, timestep):
            if timestep is not None:
                thinker_steps = visualizer.get_thinker_steps(int(timestep))
            else:
                thinker_steps = visualizer.get_thinker_steps(None)
            if stage.startswith("thinker_"):
                return gr.Dropdown(choices=thinker_steps, value=thinker_steps[0] if thinker_steps else '-', interactive=True)
            else:
                return gr.Dropdown(choices=thinker_step_placeholder, value='-', interactive=False)

        def update_content(timestep, stage, thinker_step):
            if timestep is None or stage is None or stage == "":
                return "", "", ""
            try:
                prompt, output = visualizer.get_prompt_and_output(stage, int(timestep), thinker_step)
                # Also update progression table with selected thinker if applicable
                selected_thinker_idx = visualizer.get_selected_thinker_idx(stage)
                chop_progression, thinking_progression = visualizer.get_progression_data()
                progression_html = visualizer._format_progression_table(chop_progression, thinking_progression, selected_thinker_idx)
                return prompt, output, progression_html
            except Exception as e:
                print(f"Error updating content: {e}")
                return f"Error: {str(e)}", "", ""

        def update_timestep(timestep):
            """Update stage dropdown when timestep changes"""
            if timestep is None or timestep == "":
                return gr.Dropdown(choices=[], value=None), gr.Dropdown(choices=['-'], value='-', interactive=False)
            
            try:
                stages = visualizer.get_available_stages(int(timestep))
                thinker_steps = visualizer.get_thinker_steps(int(timestep))
                
                if stages:
                    default_stage = stages[0]
                    is_thinker = default_stage.startswith("thinker_")
                    default_thinker_step = thinker_steps[0] if thinker_steps and is_thinker else '-'
                    
                    return (
                        gr.Dropdown(choices=stages, value=default_stage),
                        gr.Dropdown(
                            choices=thinker_steps if is_thinker else thinker_step_placeholder,
                            value=default_thinker_step,
                            interactive=is_thinker
                        )
                    )
                else:
                    return gr.Dropdown(choices=[], value=None), gr.Dropdown(choices=['-'], value='-', interactive=False)
            except Exception as e:
                print(f"Error updating timestep: {e}")
                return gr.Dropdown(choices=[], value=None), gr.Dropdown(choices=['-'], value='-', interactive=False)

        # Add folder browser functionality
        folder_browser.change(
            fn=update_folder_path,
            inputs=[folder_browser],
            outputs=[folder_input]
        )

        # Add refresh button functionality
        refresh_btn.click(
            fn=refresh_datasets,
            inputs=[folder_input],
            outputs=[dataset_dropdown, timestep_dropdown, stage_dropdown, thinker_step_dropdown, prompt_output, trace_output, progression_output]
        )

        # Update timesteps and thinkers when dataset changes
        dataset_dropdown.change(
            fn=update_dataset,
            inputs=[dataset_dropdown],
            outputs=[timestep_dropdown, stage_dropdown, thinker_step_dropdown, progression_output, prompt_output, trace_output]
        )

        # Update stage and thinker step dropdowns when timestep changes
        timestep_dropdown.change(
            fn=update_timestep,
            inputs=[timestep_dropdown],
            outputs=[stage_dropdown, thinker_step_dropdown]
        )

        # Update stage dropdown to show/hide thinker_step_dropdown
        stage_dropdown.change(
            fn=update_stage,
            inputs=[stage_dropdown, timestep_dropdown],
            outputs=[thinker_step_dropdown]
        )

        # Update content when any selection changes
        for control in [timestep_dropdown, stage_dropdown, thinker_step_dropdown]:
            control.change(
                fn=update_content,
                inputs=[timestep_dropdown, stage_dropdown, thinker_step_dropdown],
                outputs=[prompt_output, trace_output, progression_output]
            )

    return interface

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trace Log Visualizer")
    parser.add_argument(
        "--log",
        type=str,
        default="exp/250616_am_exp/exp_logs",
        help="Path to the trace folder containing .jsonl files"
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Launch Gradio interface with a public link"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the Gradio interface on (default: 7860)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Hostname to run the Gradio interface on (default: 127.0.0.1)"
    )
    args = parser.parse_args()
    
    interface = create_interface(args.log)
    interface.launch(
        share=args.public,
        server_port=args.port,
        server_name=args.host
    ) 