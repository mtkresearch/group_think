"""Evaluate a Group Think model (or a base-model baseline) on the paper benchmarks.

Benchmarks: BrainTeaser, ExploreToM, MMLU-Pro, MATH-500, GPQA-Diamond.
Modes:
  (default)                Group Think, group_think_cross_attend_generate_v2 (greedy)
  --use_base_inference     base model, single chain
  --use_cot_baseline       base model, single chain with a CoT prompt
  --use_parallel_sampling  base model, num_paths independent samples
                           (combine with --use_cot_baseline for the CoT prompt)

Writes <output_dir>/<dataset>_group_think_eval.jsonl, which evaluate/run_evaluation.sh consumes.
"""
import os
import json
import time
import random
import argparse
import re
from typing import List, Dict, Optional, Any, Tuple

import yaml
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

from inference_text_infilling import group_think_cross_attend_generate_v2
from baselines import base_generate, generate_parallel_samples



################################################################################
# Prompt templates (standard ones commonly used in literature)
################################################################################

SYSTEM_PROMPT_DEFAULT = (
    "You are participating in a group think session where multiple thinkers are answering the question in parallel resulting in concurrent thinking paths."
)

SYSTEM_PROMPT_COT = (
    "You are a helpful assistant. Think step by step, verify each deduction, and provide the final answer in \\boxed{<answer>}."
)

def apply_cot_prompt(user_prompt: str) -> Tuple[str, str]:
    """Return (system_prompt, user_prompt) adapted for a single-chain CoT baseline."""
    cot_user = "Let's reason about this problem carefully step by step.\n\n" + user_prompt
    return SYSTEM_PROMPT_COT, cot_user

################################################################################
# Small helpers (decoding + streaming + selection)
################################################################################
def _decode_group_think_output(out, tokenizer) -> Tuple[str, Optional[Dict[str, str]]]:
    """Return (joined_text, group_traces or None) from generator output."""
    # Baselines: dict with text and group traces
    if isinstance(out, dict):
        text = str(out.get("text", ""))
        group_traces = out.get("group_traces")
        if not isinstance(group_traces, dict):
            group_traces = None
        return text, group_traces
    # Group Think: list of PathState objects, one per thinker
    if isinstance(out, list):
        per_path_texts = []
        for p in out:
            if hasattr(p, "ids"):
                try:
                    per_path_texts.append(tokenizer.decode(p.ids[0], skip_special_tokens=True).strip())
                except Exception:
                    per_path_texts.append("")
        if per_path_texts:
            joined = "\n".join(per_path_texts)
            group_traces = {str(i): t for i, t in enumerate(per_path_texts)}
            return joined, group_traces
    # Fallback
    return str(out), None


def _build_aligned_row(row: Dict[str, Any]) -> Dict[str, Any]:
    golden_answer = row.get("gold").get('golden_answer')
    return {
        "dataset_name": f"{row['task']}_{row['index']}",
        # "question": row.get("question") or row.get("problem"),
        "question": row.get("usr_prompt") or row.get("question") or row.get("problem"),
        "answer": golden_answer,
        "answer_info": row.get("gold"),
        "group_traces": row.get("group_traces", {}),
        "evaluations": {},
        "predictions": row.get("predictions", []),
    }


def _stream_write_jsonl(aligned_path: str, obj: Dict[str, Any]):
    try:
        with open(aligned_path, "a", encoding="utf-8") as af:
            af.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


# --datasets name -> task type
DATASETS = {
    "brainteaser": "BRAINTEASER",
    "explore_tom": "EXPLORETOM",
    "mmlu_pro": "MMLU_PRO",
    "math500": "MATH",
    "gpqa_diamond": "GPQA",
}


def build_prompt_math(problem: str, use_cot: bool = False) -> Tuple[str, str]:
    user_prompt = (
        "Solve the following math problem. Show your reasoning, and put your final answer in the form "
        "\\boxed{<answer>} at the end.\n\n"
        f"Problem:\n{problem}\n"
    )
    if use_cot:
        return apply_cot_prompt(user_prompt)
    return SYSTEM_PROMPT_DEFAULT, user_prompt

def build_prompt_gpqa(question: str, options: List[str], use_cot: bool = False) -> Tuple[str, str]:
    lab_opts = []
    for i, opt in enumerate(options[:4]):
        label = chr(65 + i)
        lab_opts.append(f"{label}. {opt}")
    options_block = "\n".join(lab_opts)
    user_prompt = (
        "You will be given a graduate-level multiple-choice science question with four options.\n"
        "Choose the single best answer. Respond with only the letter A, B, C, or D, and put it in "
        "\\boxed{<letter>} at the end.\n\n"
        f"Question:\n{question}\n\nOptions:\n{options_block}\n"
    )
    if use_cot:
        return apply_cot_prompt(user_prompt)
    return SYSTEM_PROMPT_DEFAULT, user_prompt


################################################################################
# Answer normalization (gold answers)
################################################################################

def normalize_short_answer(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"[\"'`]+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = [t for t in s.split() if t not in {"a", "an", "the"}]
    return " ".join(tokens)

################################################################################
# Dataset loading (from local disk)
################################################################################

def load_local_dataset(path: str):
    from datasets import load_from_disk, load_dataset
    if os.path.isdir(path):
        try:
            ds = load_from_disk(path)
            if hasattr(ds, "keys"):
                for split in ["test", "validation", "val", "diamond", "dev", "train"]:
                    if split in ds:
                        return ds[split]
                first_key = next(iter(ds.keys()))
                return ds[first_key]
            return ds
        except Exception:
            jsonls = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".jsonl") or f.endswith(".json")]
            if not jsonls:
                raise RuntimeError(f"Could not load dataset from {path}. Not a saved dataset or JSON/JSONL directory.")
            ds = load_dataset("json", data_files=jsonls, split="train")
            return ds
    else:
        if path.endswith(".json") or path.endswith(".jsonl"):
            ds = load_dataset("json", data_files=path, split="train")
            return ds
        raise RuntimeError(f"Unsupported dataset path: {path}. Provide a saved dataset directory or a JSON/JSONL file.")


################################################################################
# Flexible field mapping for benchmarks
################################################################################

def get_field(example: Dict[str, Any], candidates: List[str], default=None):
    for k in candidates:
        if k in example and example[k] is not None:
            return example[k]
    return default

def detect_math_problem_and_answer(example: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    problem = get_field(example, ["problem", "question", "prompt", "input", "query"])
    gold = get_field(example, ["answer", "final_answer", "target", "solution"])
    return problem, gold

def extract_mc_options_from_text(text: str) -> List[str]:
    """Extract up to J options from question text."""
    if not text:
        return []
    patterns = [
        r'[\\(\\[]([A-Ja-j])[\\)\\]]\s*([^\n]+)',  # (A) option or [A] option
        r'([A-Ja-j])\.\s*([^\n]+)',          # A. option
        r'([A-Ja-j])\)\s*([^\n]+)',          # A) option
        r'\\(([A-Ja-j])\\)',
        r'\[([A-Ja-j])\]',
        r'([A-Ja-j])\.',
        r'([A-Ja-j])\)',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if len(matches) >= 2:
            sorted_matches = sorted(matches, key=lambda x: x[0].upper())
            # Group and keep in alpha order A..J without duplicates
            seen = set()
            opts = []
            for lbl, opt in sorted_matches:
                lbl_u = lbl.upper()
                if lbl_u not in seen:
                    seen.add(lbl_u)
                    opts.append(opt.strip())
            # Return contiguous from A upward if possible
            return opts
    return []

def detect_gpqa_fields(example: Dict[str, Any]) -> Tuple[Optional[str], List[str], Optional[str]]:
    question = get_field(example, ["question", "problem", "prompt", "input", "query"])
    options = get_field(example, ["choices", "options"])
    if options and isinstance(options, list) and options and isinstance(options[0], dict):
        # try map dict choices to text
        new_opts = []
        for c in options:
            if isinstance(c, dict):
                if "text" in c:
                    new_opts.append(c["text"])
                elif "label" in c:
                    new_opts.append(c["label"])
        if len(new_opts) >= 2:
            options = new_opts
    if not options:
        options = [example.get(key) for key in ["A", "B", "C", "D"] if example.get(key)]
        if len(options) != 4:
            options = None
    if not options and question:
        options = extract_mc_options_from_text(question)
    answer = get_field(example, ["answer", "correct", "label", "gold", "answerKey"])
    if isinstance(answer, str):
        answer = answer.strip().upper()
        if answer in ["A", "B", "C", "D"]:
            return question, options or [], answer
    ans_idx = get_field(example, ["answer_idx", "answer_index", "label_idx", "gold_idx"])
    if ans_idx is not None:
        try:
            idx = int(ans_idx)
            if 0 <= idx < 4:
                return question, options or [], chr(65 + idx)
        except (ValueError, TypeError):
            pass
    return question, options or [], None


################################################################################
# Model loading
################################################################################

def load_model_and_tokenizer(
    model_path: str,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    trust_remote_code: bool = True,
):
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    # Sampling config used by the baselines (Group Think decoding is greedy).
    if hasattr(model, "generation_config"):
        gen_cfg = GenerationConfig.from_model_config(model.config)
        gen_cfg.temperature = 0.7
        gen_cfg.top_p = 0.95
        gen_cfg.do_sample = True
        model.generation_config = gen_cfg

    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


################################################################################
# Inference
################################################################################

def set_random_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _run_inference(
    model,
    tokenizer,
    usr_prompt: str,
    system_prompt: Optional[str],
    k: int,
    seeds: List[int],
    num_paths: int,
    shift: int,
    max_path_tokens: int,
    use_base_inference: bool,
    use_cot_baseline: bool,
    use_parallel_sampling: bool,
    batch_size: int,
) -> Tuple[List[str], Optional[Dict[str, str]]]:
    """Run k generations. Returns (pred_texts, group_traces of the first sample)."""
    inf_func = group_think_cross_attend_generate_v2
    if use_base_inference:
        inf_func = base_generate
        system_prompt = None  # base_generate uses "You are a helpful assistant."
    elif use_cot_baseline and not use_parallel_sampling:
        inf_func = base_generate
    elif use_parallel_sampling:
        system_prompt = None  # generate_parallel_samples uses "You are a helpful assistant."
        try:
            out = generate_parallel_samples(
                model=model,
                tokenizer=tokenizer,
                prompt=usr_prompt,
                system_prompt=system_prompt,
                num_paths=num_paths,
                max_path_tokens=max_path_tokens,
                batch_size=batch_size,
                verbose=False,
            )
            return [out["text"]], out["group_traces"]
        except Exception as e:
            return [f"<<PARALLEL_SAMPLING_ERROR: {e}>>"] * k, None

    pred_texts = []
    group_traces_first_sample = None
    for j in range(k):
        seed = seeds[j] if j < len(seeds) else random.randint(0, 10**9)
        set_random_seed(seed)
        try:
            out = inf_func(
                model=model,
                tokenizer=tokenizer,
                prompt=usr_prompt,
                system_prompt=system_prompt,
                num_paths=num_paths,
                shift=shift + j * 17,
                max_path_tokens=max_path_tokens,
                verbose=False,
            )
            text, gt = _decode_group_think_output(out, tokenizer)
            if j == 0 and gt is not None:
                group_traces_first_sample = gt
        except Exception as e:
            text = f"<<GENERATION_ERROR: {e}>>"
        pred_texts.append(text)

    return pred_texts, group_traces_first_sample



def evaluate_dataset(
    model,
    tokenizer,
    dataset,
    task_name: str,
    k: int,
    seeds: List[int],
    num_paths: int,
    shift: int,
    max_path_tokens: int,
    system_prompt_override: Optional[str] = None,
    verbose: bool = False,
    aligned_path: Optional[str] = None,
    stream: bool = False,
    max_samples: int = -1,
    use_base_inference: bool = False,
    use_cot_baseline: bool = False,
    use_parallel_sampling: bool = False,
    batch_size: int = 4,
) -> Dict[str, Any]:
    _map_idx_to_ch = {i: c for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    results = []
    total = len(dataset)
    if max_samples > 0:
        total = min(total, max_samples)

    for idx in tqdm(range(total), total=total, desc=f"Eval {task_name}"):
        ex = dataset[idx]

        # Build prompts and golds
        options = None
        allowed_letters = None
        if task_name == "MATH":
            problem, gold = detect_math_problem_and_answer(ex)
            if not problem or gold is None:
                continue
            sys_prompt, usr_prompt = build_prompt_math(problem, use_cot_baseline)
            gold_norm = {"golden_answer": str(gold)}
            query_text = problem

        elif task_name == "GPQA":
            question, opts, gold_letter = detect_gpqa_fields(ex)
            if (not question) or (not opts) or (gold_letter is None):
                continue
            sys_prompt, usr_prompt = build_prompt_gpqa(question, opts, use_cot_baseline)
            gold_norm = {"golden_answer": str(gold_letter), "gold_letter": gold_letter, "allowed": opts}
            query_text = question
            options = opts

        elif task_name == "BRAINTEASER":
            # Raw HF dataset format: ex['question']['stem'], ex['question']['choices'], ex['answerKey']
            question = ex['question']['stem']
            choices = ex['question']['choices']
            answer_key = ex['answerKey']
            choices_str = '\n'.join([f"{c['label']}: {c['text']}" for c in choices])
            # Extract options from choices
            allowed_letters = []
            for choice in choices:
                allowed_letters.append(choice['label'])
            letters_str = ", ".join(allowed_letters)
            gold_letter = answer_key
            
            usr_prompt = (
                "You will be given a multiple-choice question.\n"
                f"Choose the single best answer. Respond with only one of the letters {letters_str}, "
                "and put it in \\boxed{<letter>} at the end.\n\n"
                f"Question:\n{question}\n\nAnswer Options:\n{choices_str}\n"
            )
            sys_prompt = SYSTEM_PROMPT_DEFAULT
            if use_cot_baseline:
                sys_prompt, usr_prompt = apply_cot_prompt(usr_prompt)
            gold_norm = {"gold_letter": gold_letter, "allowed": allowed_letters, "golden_answer": gold_letter}
            options = choices
            query_text = question

        elif task_name == "EXPLORETOM":
            problem = ex["question"]
            infilled_story = ex["infilled_story"]
            query_text=f"Here a story: {infilled_story}\nFrom the story, answer this question: {problem}"
            golden_answer=normalize_short_answer(ex["expected_answer"])
            
            usr_prompt = (
                "You are given a story and a question that can be answered based on the story.\n\n"
                "Provide the single best short answer.\n"
                "Put only the final answer at the end in \\boxed{<answer>} format.\n\n"
                "------"
                f"{query_text}"
            )
            sys_prompt = SYSTEM_PROMPT_DEFAULT
            if use_cot_baseline:
                sys_prompt, usr_prompt = apply_cot_prompt(usr_prompt)            
            gold_norm = {"freeform": golden_answer, "golden_answer": golden_answer}
            options = None

        elif task_name == "MMLU_PRO":
            question = ex['question']
            
            ans_choices = ex["options"]
            answer_options = ""
            allowed_letters = []
            for ans_idx, ans in enumerate(ans_choices):
                ans_ch = _map_idx_to_ch[ans_idx]
                answer_options += f"{ans_ch}. {ans}\n"
                allowed_letters.append(ans_ch)
            letters_str = ", ".join(allowed_letters)
            
            ans_idx = ex['answer_index']
            gold_letter = _map_idx_to_ch[ans_idx]

            usr_prompt = (
                "You will be given a multiple-choice question.\n"
                f"Choose the single best answer. Respond with only one of the letters {letters_str}, "
                "and put it in \\boxed{<letter>} at the end.\n\n"
                f"Question:\n{question}\n\nAnswer options:\n{answer_options}\n"
            )            
            sys_prompt = SYSTEM_PROMPT_DEFAULT
            if use_cot_baseline:
                sys_prompt, usr_prompt = apply_cot_prompt(usr_prompt)
            gold_norm = {"gold_letter": gold_letter, "allowed": allowed_letters, "golden_answer": gold_letter}
            query_text = question
            options = ans_choices

        else:
            raise ValueError(f"Unknown task: {task_name}")

        system_prompt = system_prompt_override or sys_prompt
        
        pred_texts, group_traces_first_sample = _run_inference(
            model=model,
            tokenizer=tokenizer,
            usr_prompt=usr_prompt,
            system_prompt=system_prompt,
            k=k,
            seeds=seeds,
            num_paths=num_paths,
            shift=shift,
            max_path_tokens=max_path_tokens,
            use_base_inference=use_base_inference,
            use_cot_baseline=use_cot_baseline,
            use_parallel_sampling=use_parallel_sampling,
            batch_size=batch_size,
        )

        row = {
            "index": idx,
            "task": task_name,
            "gold": gold_norm,
            "predictions": pred_texts,
            "k": k,
            "usr_prompt": usr_prompt
        }

        if task_name == "MATH":
            row["problem"] = query_text
            row["question"] = query_text
        else:
            row["question"] = query_text
            if options:
                row["options"] = options
        if group_traces_first_sample is not None:
            row["group_traces"] = group_traces_first_sample
        results.append(row)

        # Stream the aligned JSONL consumed by evaluate/
        if stream and aligned_path is not None:
            _stream_write_jsonl(aligned_path, _build_aligned_row(row))

    return {"details": results}


################################################################################
# CLI and main
################################################################################

def save_hyperparameters_report(args, output_dir: str):
    if args.use_parallel_sampling:
        mode = "parallel_sampling" + ("_cot" if args.use_cot_baseline else "")
    elif args.use_cot_baseline:
        mode = "cot"
    elif args.use_base_inference:
        mode = "base"
    else:
        mode = "group_think_cross_attend_generate_v2"
    report = {"mode": mode, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args)}
    report_path = os.path.join(output_dir, "report.yaml")
    with open(report_path, "w", encoding="utf-8") as f:
        yaml.dump(report, f, default_flow_style=False, indent=2, allow_unicode=True)
    return report_path


def parse_args():
    ap = argparse.ArgumentParser(description="Run a Group Think model or a base-model baseline on the paper benchmarks.")
    ap.add_argument("--model_path", type=str, required=True, help="Group Think checkpoint or base model.")
    ap.add_argument("--data_dir", type=str, required=True,
                    help="Directory with one saved dataset (or JSON/JSONL) per benchmark: "
                         + ", ".join(DATASETS))
    ap.add_argument("--datasets", type=str, default=",".join(DATASETS),
                    help="Comma-separated subset of: " + ", ".join(DATASETS))
    ap.add_argument("--max_samples", type=int, default=-1, help="Max examples per dataset (first N). -1 = all.")

    ap.add_argument("--num_paths", type=int, default=4, help="Number of thinkers (or parallel samples).")
    ap.add_argument("--max_path_tokens", type=int, default=512, help="Token budget per thinker.")
    ap.add_argument("--shift", type=int, default=3000, help="Position-id offset between thinkers (must match training).")
    ap.add_argument("--k", type=int, default=1, help="Independent generations per example (the paper uses 1).")
    ap.add_argument("--seeds", type=int, nargs="*", default=[42], help="Seeds for the k generations.")
    ap.add_argument("--system_prompt", type=str, default=None,
                    help="Override the system prompt (Group Think and single-chain CoT modes).")

    ap.add_argument("--use_base_inference", action="store_true", help="Base model, single chain.")
    ap.add_argument("--use_cot_baseline", action="store_true", help="CoT prompt (single chain, or with --use_parallel_sampling).")
    ap.add_argument("--use_parallel_sampling", action="store_true", help="num_paths independent samples from the base model.")
    ap.add_argument("--batch_size", type=int, default=2, help="Batch size for parallel sampling.")

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--device_map", type=str, default="auto")
    ap.add_argument("--output_dir", type=str, default="eval_outputs")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.use_base_inference and (args.use_cot_baseline or args.use_parallel_sampling):
        ap.error("--use_base_inference cannot be combined with other modes")
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    save_hyperparameters_report(args, args.output_dir)
    print(args)

    model, tokenizer = load_model_and_tokenizer(
        model_path=args.model_path, dtype=args.dtype, device_map=args.device_map,
    )

    names = [s.strip().lower() for s in args.datasets.split(",") if s.strip()]
    for name in names:
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset {name}. Valid: {list(DATASETS)}")

    for outfile in names:
        task_name = DATASETS[outfile]
        ds = load_local_dataset(os.path.join(args.data_dir, outfile))
        print(f"Running {outfile} ...")
        start = time.time()
        aligned_path = os.path.join(args.output_dir, f"{outfile}_group_think_eval.jsonl")
        open(aligned_path, "w", encoding="utf-8").close()
        out = evaluate_dataset(
            model=model,
            tokenizer=tokenizer,
            dataset=ds,
            task_name=task_name,
            k=args.k,
            seeds=args.seeds,
            num_paths=args.num_paths,
            shift=args.shift,
            max_path_tokens=args.max_path_tokens,
            system_prompt_override=args.system_prompt,
            verbose=args.verbose,
            aligned_path=aligned_path,
            stream=True,
            max_samples=args.max_samples,
            use_base_inference=args.use_base_inference,
            use_cot_baseline=args.use_cot_baseline,
            use_parallel_sampling=args.use_parallel_sampling,
            batch_size=args.batch_size,
        )
        elapsed = time.time() - start
        with open(os.path.join(args.output_dir, f"{outfile}_details.jsonl"), "w", encoding="utf-8") as f:
            for row in out["details"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{outfile}: {len(out['details'])} examples, time={elapsed:.1f}s")


if __name__ == "__main__":
    main()
