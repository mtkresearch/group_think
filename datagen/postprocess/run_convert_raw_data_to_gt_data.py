import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import yaml
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Convert raw logs with few_words_summary.json into group_think_data.jsonl")
	parser.add_argument("input", type=str, help="Path to a directory containing few_words_summary.json files (recursively)")
	parser.add_argument("output", type=str, help="Path to an output directory where a timestamped folder will be created and group_think_data.jsonl saved")
	parser.add_argument("--min-collab", type=int, default=1, help="Minimum collaborativeness score (inclusive). Default: 1")
	parser.add_argument("--min-num-thinkers", type=int, default=1, help="Minimum number of thinkers meeting min-collab at specified turn. Default: 1")
	parser.add_argument("--turn", type=int, default=None, help="Specific turn to use for evaluation and filtering (0-indexed). If not specified, uses the last turn.")
	parser.add_argument("--tokenizer", type=str, default=None, help="Path to a local Hugging Face tokenizer to use for token counting filter")
	parser.add_argument("--n_toks_per_turn", type=int, default=None, help="Expected rough number of tokens per generation turn for token ratio filtering")
	parser.add_argument("--token-ratio", type=float, default=0.2, help="Maximum allowed ratio of tokens at selected turn over (num_turns * n_toks_per_turn). Default: 0.4")
	parser.add_argument("--debug", action="store_true", help="Debug mode: no files written; print per-sample decisions and final stats")
	return parser.parse_args()


def find_summary_files(root: Path) -> List[Path]:
	matches: List[Path] = []
	for dirpath, dirnames, filenames in os.walk(root):
		# Ignore any directory whose name starts with "filtered_logs"
		dirnames[:] = [d for d in dirnames if not d.startswith("filtered_logs")]
		for fname in filenames:
			if fname == "few_words_summary.json":
				matches.append(Path(dirpath) / fname)
	return matches


def load_json(path: Path) -> Any:
	with path.open("r", encoding="utf-8") as f:
		return json.load(f)


def extract_turn_scores(evaluations: Dict[str, Dict[str, List[Any]]], turn: int = None) -> Dict[str, Dict[str, Any]]:
	# Returns per-thinker values for required metrics at specified turn (or last turn if not specified)
	result: Dict[str, Dict[str, Any]] = {}
	# Identify thinker ids from any metric (use judge_golden_score if present)
	metric = evaluations.get("judge_golden_score") or {}
	thinker_ids = list(metric.keys())
	# If not found, fallback to judge_collaborative or judge_repetition
	if not thinker_ids:
		metric = evaluations.get("judge_collaborative") or {}
		thinker_ids = list(metric.keys())
	if not thinker_ids:
		metric = evaluations.get("judge_repetition") or {}
		thinker_ids = list(metric.keys())

	for tid in thinker_ids:
		result[tid] = {}
		for key in ("judge_golden_score", "judge_collaborative", "judge_repetition"):
			arr = evaluations.get(key, {}).get(tid)
			if isinstance(arr, list) and len(arr) > 0:
				# Use specified turn index, or last turn if not specified
				if turn is not None:
					if turn < len(arr):
						result[tid][key] = arr[turn]
					else:
						result[tid][key] = None  # Turn index out of bounds
				else:
					result[tid][key] = arr[-1]  # Last turn
			else:
				result[tid][key] = None
	return result


def compute_token_ratio_filter(sample: Dict[str, Any], 
                               tokenizer: Any,
                               n_toks_per_turn: Optional[int], 
                               turn: Optional[int], 
                               ratio_threshold: float = 0.2) -> Tuple[bool, str]:
	"""Return (ok, reason). If tokenizer or n_toks_per_turn not provided, skip with ok=True.

	- Tokenize strings at the selected round (per thinker) and sum token counts.
	- Compute ratio = tokens_at_that_turn_total / (num_turns * n_toks_per_turn).
	- Reject if ratio > ratio_threshold.
	"""
	if tokenizer is None or not n_toks_per_turn:
		return True, "skip token ratio filter (no tokenizer or n_toks_per_turn)"

	group_traces = sample.get("group_traces", {})
	if not isinstance(group_traces, dict) or not group_traces:
		raise RuntimeError(f"Invalide group traces - {group_traces}")

	num_turns = len(group_traces["0"])
	if num_turns == 0:
		raise RuntimeError(f"No Turns in group traces.")

	# Select index for this check
	if turn is None:
		idx = num_turns - 1
	else:
		idx = turn

	estimate_num_toks = float(turn + 1) * n_toks_per_turn
 
	tok_lengths = []
	for thinker_i, traces in group_traces.items():
		tok_lengths.append(len(tokenizer.encode(traces[idx])))
	max_tok_len = max(tok_lengths)
	
	ratio = max_tok_len / estimate_num_toks - 1
	if ratio > ratio_threshold:
		return False, f"reject: token ratio {ratio:.2%} exceeds {int(ratio_threshold*100)}% (max_tokens_at_turn={max_tok_len}, esimtate_toks_at_turn={estimate_num_toks}, n_toks_per_turn={n_toks_per_turn})"
	
	return True, f"accept: token ratio {ratio:.2%} within threshold"


def evaluate_filters(evaluations: Dict[str, Dict[str, List[Any]]], min_collab: int, min_num_thinkers: int, turn: int = None) -> Tuple[bool, str, Dict[str, Dict[str, Any]]]:
	turn_scores = extract_turn_scores(evaluations, turn)
	turn_desc = f"turn {turn}" if turn is not None else "last turn"
	any_correct = any(v.get("judge_golden_score") == 1 for v in turn_scores.values())
	if not any_correct:
		return False, f"reject: no correct thinker at {turn_desc}", turn_scores
	num_collab = sum(1 for v in turn_scores.values() if isinstance(v.get("judge_collaborative"), (int, float)) and v.get("judge_collaborative") >= min_collab)
	if num_collab < min_num_thinkers:
		return False, f"reject: only {num_collab} thinkers with collab >= {min_collab} at {turn_desc} (min required {min_num_thinkers})", turn_scores
	return True, f"accept: {num_collab} thinkers with collab >= {min_collab} at {turn_desc}", turn_scores


def build_output_record(sample: Dict[str, Any]) -> Dict[str, Any]:
	# Keep only the last trace string from the last round for each thinker
	# Note: This always uses the last turn for group_traces regardless of the --turn parameter
	group_traces_raw: Dict[str, List[str]] = sample.get("group_traces", {})
	group_traces_out: Dict[str, str] = {}
	for tid, texts in group_traces_raw.items():
		if isinstance(texts, list) and len(texts) > 0:
			last_text = texts[-1]
			group_traces_out[tid] = last_text if isinstance(last_text, str) else ""
		else:
			group_traces_out[tid] = ""

	# evaluations: include only required metrics as-is
	evals = sample.get("evaluations", {})
	needed = {"judge_golden_score", "judge_collaborative", "judge_repetition"}
	evaluations_out: Dict[str, Dict[str, List[Any]]] = {}
	for key in needed:
		if key in evals and isinstance(evals[key], dict):
			evaluations_out[key] = evals[key]
		else:
			evaluations_out[key] = {}

	return {
		"dataset_name": sample.get("dataset_name"),
		"question": sample.get("question"),
		"answer": sample.get("golden_answer"),
		"group_traces": group_traces_out,
		"evaluations": evaluations_out,
	}


def main() -> None:
	args = parse_args()
	input_root = Path(args.input).expanduser().resolve()
	output_root = Path(args.output).expanduser().resolve()

	# Prepare tokenizer if provided
	tokenizer = None
	if getattr(args, "tokenizer", None):
		try:
			tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True, local_files_only=True)
		except Exception as ex:
			print(f"warning: failed to load tokenizer from {args.tokenizer}: {ex}. Proceeding without token filter.")

	summary_files = find_summary_files(input_root)
	print(f"found {len(summary_files)} few_words_summary.json files under {input_root}")

	accepted = 0
	written = 0
	decisions: List[Dict[str, Any]] = []

	out_path: Path = None  # type: ignore
	report_path: Path = None  # type: ignore
	out_dir: Path = None  # type: ignore
	writer = None

	if not args.debug:
		# NOTE2: append turn/min_collab/min_num_thinkers and timestamp to the provided output dirname
		timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
		turn_seg = f"turn{args.turn if args.turn is not None else 'last'}"
		cfg_seg = f"{turn_seg}_minc{args.min_collab}_minn{args.min_num_thinkers}"
		out_dir = output_root.with_name(f"{output_root.name}_" + cfg_seg + "_" + timestamp)
		out_dir.mkdir(parents=True, exist_ok=True)
		out_path = out_dir / "group_think_data.jsonl"
		report_path = out_dir / "report.yaml"
		writer = out_path.open("w", encoding="utf-8")

	try:
		for fp in summary_files:
			status_msg = ""
			try:
				data = load_json(fp)
				if not isinstance(data, dict):
					status_msg = "reject: file JSON is not an object"
					print(f"{fp}: {status_msg}")
					decisions.append({"path": str(fp), "dataset_name": None, "accepted": False, "reason": status_msg})
					continue
				dataset_name = data.get("dataset_name")
				evals = data.get("evaluations")
				if not isinstance(evals, dict):
					status_msg = "reject: missing or invalid evaluations"
					print(f"{fp}: {status_msg}")
					decisions.append({"path": str(fp), "dataset_name": dataset_name, "accepted": False, "reason": status_msg})
					continue
				ok, reason, turn_scores = evaluate_filters(evals, args.min_collab, args.min_num_thinkers, args.turn)
				status_msg = reason
				print(f"{fp}: {status_msg}")
				if not ok:
					decisions.append({"path": str(fp), "dataset_name": dataset_name, "accepted": False, "reason": status_msg})
					continue

				# Token ratio filter at selected turn
				ok_tokens, reason_tokens = compute_token_ratio_filter(
					data,
					tokenizer,
					getattr(args, "n_toks_per_turn", None),
					args.turn,
					ratio_threshold=float(getattr(args, "token_ratio", 0.4)),
				)
				print(f"{fp}: {reason_tokens}")
				if not ok_tokens:
					decisions.append({"path": str(fp), "dataset_name": dataset_name, "accepted": False, "reason": reason_tokens})
					continue
				accepted += 1
				decisions.append({"path": str(fp), "dataset_name": dataset_name, "accepted": True, "reason": status_msg})
				if not args.debug and writer is not None:
					record = build_output_record(data)
					writer.write(json.dumps(record, ensure_ascii=False) + "\n")
					written += 1
			except Exception as ex:
				msg = f"reject: exception while processing: {ex}"
				print(f"{fp}: {msg}")
				decisions.append({"path": str(fp), "dataset_name": None, "accepted": False, "reason": msg})
				continue
	finally:
		if writer is not None:
			writer.close()

	print(f"accepted {accepted} / {len(summary_files)}")
	if not args.debug:
		print(f"written {written} samples to {out_path}")
		# Write report.yaml
		report = {
			"found": len(summary_files),
			"accepted": accepted,
			"written": written,
			"min_collab": args.min_collab,
			"min_num_thinkers": args.min_num_thinkers,
			"turn": args.turn,
			"source_dir": str(input_root),
			"samples": decisions,
		}
		with report_path.open("w", encoding="utf-8") as rf:
			yaml.safe_dump(report, rf, allow_unicode=True, sort_keys=False, indent=2)
		print(str(out_path))


if __name__ == "__main__":
	main()
