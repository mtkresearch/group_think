#!/usr/bin/env python3
"""
Usage
-----
>>> cfg = OrchestratorConfig(
...     thinker_system_prompt="You are a thinker …",
...     orchestrator_system_prompt="You are the orchestrator …",
...     thinking_about_thinking_prompts=["", "I think I should verify …", …],
... )
>>> algo = FewWordsOrchestrator(cfg, thinker_model, orchestrator_model)
>>> asyncio.run(algo.run("What is 1+1?", ref_answer="2", golden_answer="2"))
"""
from __future__ import annotations

import asyncio
import copy
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Dict, Tuple
import json
import argparse
import tempfile
import os
import sys
import yaml
import logging
from rich import print
from collections import defaultdict


# sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.chat import Chat, Message
from src.models.model_factory import ModelFactory
from src.models.implementations.openrouter_models import SGLangBase

from reward import RewardArguments, get_reward_funcs

# ---------------------------------------------------------------------------
# ⬇️ Configuration & State dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FewWordsOrcheConfig:
    """Reader‑friendly wrapper around the spec inputs."""

    # ---- Prompts (St, So, and instruction strings) ------------------------
    thinker_system_prompt: str  # St
    orchestrator_system_prompt: str  # So

    thinker_initial_instruction: str = ""
    thinker_gen_instruction: str = ""
    orchestrator_chop_instruction: str = ""
    orchestrator_select_instruction: str = ""
    thinker_adapt_instruction: str = ""
    thinker_impl_instruction: str = ""
    
    # ---- Orchestrator as judge -------
    use_orche_judge: bool = True
    orche_judge_every_k_rounds: int = 3
    orchestrator_judge_instruction: str = ""
    
    # ---- Orchestrator's initial selection of tat -----------------------------------
    # use_orchestrator_initial_select: bool = False           # legacy; use by default
    orchestrator_initial_select_instruction: str = ""   # only used for the selection of tat in the first round
    thinker_initial_adapt_tat_instruction: str = "" # only used for the thinker generation in the initial run
    thinker_initial_impl_tat_instruction: str = "" # only used for the thinker generation in the initial run
    thinker_initial_gen_w_tat_instruction: str = "" # only used for the thinker generation in the initial run
    
    # ---- Thinker adapt-gen mode (no implementation) ----------------------
    use_thinker_adapt_gen_mode: bool = False
    thinker_adapt_gen_mode_adapt_instruction: str = ""
    thinker_adapt_gen_mode_gen_instruction: str = ""
    thinker_adapt_gen_mode_initial_adapt_tat_instruction: str = ""
    thinker_adapt_gen_mode_initial_gen_w_tat_instruction: str = ""

    merge_adapt_inner_voice_to_past_response: bool = False # whether to concat the adapted inner voice as part of the response. Not implemented atm
    
    # ---- One thinker generate an answer at the end of each turn
    use_thinker_ans_gen_mode: bool = False
    thinker_ans_gen_instruction: str = ""
    orchestrator_turn_ans_eval_instruction: str = ""
    
    # ---- Orche chop-select-adapt mode 
    use_orche_csa_mode: bool = False
    orchestrator_initial_csa_instruction: str = ""
    orchestrator_csa_instruction: str = ""
    
    # ----- use prefill logic ----
    # NOTE: when using prefill logic for local hosted model. The session may end earlier before the end of the round. 
    use_prefill_logic: bool = False     # TODO: not working atm. Need to use this together with appropriate model
    thinker_adapt_gen_mode_prefill_gen_instruction: str = ""
    thinker_prefill_gen_instruction: str = ""

    # ----- use open-ended mode ----
    use_open_ended_mode: bool = False

    # ---- Think‑ahead prompts ---------------------------------------------
    thinking_about_thinking_prompts: List[str] = field(default_factory=list)
    thinking_about_thinking_initial_prompts: List[str] = field(default_factory=list)        # this is used at round 0 only for initialization
    
    # ---- Control hyper‑parameters (N, K, T, M, J) -------------------------
    num_thinkers: int = 2  # N
    num_rounds: int = 4  # K
    message_window: int = 3  # T           # legacy: too expensive to do messges
    edit_last_m_words: int = 100  # M
    tag_every_j_words: int = 5  # J
    atomic_message_round: bool = True     # TODO: to be deprecated # do not provide previous rounds as part of the input

    # ---- V2 micro-round & redundancy settings ----------------------------
    recent_workspace_rounds: int = 1
    redundancy_check_every_k_rounds: int = 3
    redundancy_similarity_threshold: float = 0.8
    redundancy_check_instruction: str = ""
    sentences_per_micro_turn: int = 1
    keep_incomplete_tail: bool = False

    # ---- Generation limits ------------------------------------------------
    thinker_max_tokens: int = 256
    thinker_adapt_max_tokens: int = 1024
    thinker_impl_max_tokens: int = 1024
    thinker_ans_max_tokens: int = 1024
    orchestrator_max_tokens: int = 1024


@dataclass
class RoundState:
    """Container for *all* per‑round artefacts (maps TM / TO / … from spec)."""

    # Messages ⇄ Thinkers / Orchestrator (TM / TO)
    thinker_msgs: Dict[str, List[Dict[str, str]]] = field(default_factory=lambda: defaultdict(list))
    thinker_ans_msgs: List[Dict[str, str]] = field(default_factory=list)
    orchestrator_msgs: List[Dict[str, str]] = field(default_factory=list)
    orchestrator_judge_msgs: Dict[str, List[Dict[str, str]]] = field(default_factory=lambda: defaultdict(list))
    orchestrator_turn_ans_eval_msgs: List[Dict[str, str]] = field(default_factory=list)

    # Continuation traces (GT, Gr)
    group_traces: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))      # GT
    raw_generations: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))   # Gr

    group_ans_traces: List[str] = field(default_factory=list)
    orche_turn_eval_traces: List[str] = field(default_factory=list)
    
    # Evaluator traces
    judge_traces: Dict[str, Dict[str, str]] = field(default_factory=lambda: defaultdict(dict))
    
    # correctness:
    #   thinker i:
    #       [0.0, 1.0, 1.0, ...]
    # repetitiveness:
    # ...
    evaluations: Dict[str, Dict[str, List[float]]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(list)))
    
    # Tagged / edited traces (Ttag, TE)
    tagged_conts: List[str] = field(default_factory=list)            # Ttag
    edited_conts: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))            # TE

    # Orchestrator decisions (C, IV, STAT, SR)
    chop_points: List[int] = field(default_factory=list)             # C
    tat_ids: Dict[str, List[int]] = field(default_factory=lambda: defaultdict(list))           # IV
    tat_texts: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))         # STAT
    # tat_reasons: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))       # SR
    orche_advice_texts: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list)) # Ao

    # Inner‑voice evolution (AIV, IIV)
    adapted_inner: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))     # AIV
    implemented_inner: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list)) # IIV

    # V2 per-round indexed storage
    round_traces: Dict[int, Dict[int, str]] = field(default_factory=lambda: defaultdict(dict))        # round_traces[round_k][thinker_idx] = full text
    micro_rounds: Dict[int, Dict[int, List[str]]] = field(default_factory=lambda: defaultdict(dict))  # micro_rounds[round_k][thinker_idx] = [sentence_1, ...]
    tails: Dict[int, Dict[int, str]] = field(default_factory=lambda: defaultdict(dict))               # tails[round_k][thinker_idx] = incomplete trailing sentence

    # Log costs
    stage_costs: Dict[str, Dict[str, Any]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))

# ---------------------------------------------------------------------------
# ⬇️ Helper functions
# ---------------------------------------------------------------------------

def tag_text(text: str, *, m_last_words: int, j_every_words: int) -> str:
    """Tag the *last* **m_last_words** words every **j_every_words** words."""
    words = text.split()
    tail = words[-m_last_words:] if m_last_words > 0 else words
    head = words[:-m_last_words] if m_last_words < len(words) else []

    tagged_tail: List[str] = []
    box_id = 0
    for i in range(0, len(tail), j_every_words):
        chunk = " ".join(tail[i : i + j_every_words])
        tagged_tail.append(f"\\box{{{box_id}}}{chunk}")
        box_id += 1
    tagged_tail.append(f"\\box{{{box_id}}}")
    return " ".join(head + tagged_tail)


def edit_by_chop(tagged: str, chop_point: int) -> str:
    """Return the text up to the chop_point (exclusive), with all box tags removed."""
    parts = re.split(r"(\\box\{\d+\})", tagged)
    box_indices = [i for i, p in enumerate(parts) if re.fullmatch(r"\\box\{\d+\}", p)]
    if not box_indices:
        return tagged
    out = []
    # Always include the head if it exists and is non-empty
    if parts[0].strip():
        out.append(parts[0])
    # Now process each box/text pair
    for idx in box_indices:
        box_id = int(re.findall(r"\\box\{(\d+)\}", parts[idx])[0])
        if box_id >= chop_point:
            break
        if idx + 1 < len(parts):
            out.append(parts[idx + 1])
    return "".join(out).strip()


def extract_box_ids(box_payload: str, expected: int, max_box_id: int) -> List[int]:
    """Return the list of integers inside the first `<box>…</box>` found, capped by max_box_id. If an id >= max_box_id, replace with 0. Always return a list of length 'expected'."""
    # match = re.search(r"<box>([\d,\s]+)</box>", box_payload)
    match = re.search(r"<box>([^<]+)</box>", box_payload)
    if not match:
        return [0] * expected

    ids = [0] * expected
    for i, s in enumerate(match.group(1).split(',')[:expected]):
        digit_s = s.strip()
        try:
            num = int(digit_s)
            if num < max_box_id:
                ids[i] = num
            # else: already 0 by default
        except ValueError:
            # Invalid non-numeric ID, keep as 0
            pass

    return ids


def extract_advice_texts(payload: str, expected: int) -> List[str]:
    """Return the list of texts found inside <reason>...</reason> tags. Pads with empty strings if fewer than expected are found."""
    reasons = re.findall(r"<reason>(.*?)</reason>", payload, re.DOTALL)
    reasons = reasons[:expected]
    return reasons + [""] * (expected - len(reasons))

def extract_adapted_inner_voices(payload: str, expected: int) -> List[str]:
    """Return the list of texts found inside <adapted>...</adapted> tags. Pads with empty strings if fewer than expected are found."""
    reasons = re.findall(r"<adapted>(.*?)</adapted>", payload, re.DOTALL)
    reasons = reasons[:expected]
    return reasons + [""] * (expected - len(reasons))

def extract_single_box(box_payload: str, default: int) -> int:
    match = re.search(r"\\box\{(\d+)\}", box_payload)
    return int(match.group(1)) if match else default

def extract_terminate_at_box(box_payload: str, default: int) -> int:
    match = re.search(r"\\terminate_at_box\{(\d+)\}", box_payload)
    return int(match.group(1)) if match else default

def extract_terminate_point(payload: str, default: int) -> int:
    """
    Return the integer found inside <terminate>number</terminate> tags.
    If multiple tags are present, use the last. If no tag is found, return default.
    """
    # match = re.search(r"<terminate>(\d+)</terminate>", payload, re.DOTALL)
    # return int(match.group(1)) if match else default

    # Find every integer between <terminate> … </terminate> tags
    matches = re.findall(r"<terminate>\s*([+-]?\d+)\s*</terminate>", payload)
    numbers = [int(m) for m in matches]
    if not numbers:
        return default
    
    return numbers[-1]

def extract_judge_score(payload: str, default: int, type: str) -> int:
    """
    Return the integer found inside <type>number</type> tags.
    If multiple tags are present, use the last. If no tag is found, return default.
    """
    # Find every integer between <{type}> … </{type}> tags
    matches = re.findall(r"<" + type + r">\s*([+-]?\d+)\s*</" + type + r">", payload)
    numbers = [int(m) for m in matches]
    if not numbers:
        return default
    
    return numbers[-1]

def extract_adapted_inner_voice_text(payload: str, expected: int = 1) -> List[str]:
    """Return the text found inside <adapted_inner_voice>...</adapted_inner_voice> tags. """
    impls = re.findall(r"<adapted_inner_voice>(.*?)</adapted_inner_voice>", payload, re.DOTALL)
    impls = impls[:expected]
    if len(impls):
        return impls[0]
    return payload


def extract_impl_inner_voice_text(payload: str, expected: int = 1) -> List[str]:
    """Return the text found inside <impl_inner_voice>...</impl_inner_voice> tags. """
    impls = re.findall(r"<impl_inner_voice>(.*?)</impl_inner_voice>", payload, re.DOTALL)
    impls = impls[:expected]
    if len(impls):
        return impls[0]
    return payload


HOGWILD_END_CHARS = ['.', '?', '!', '。', '۔', '؟', '।', '…', '‽', '！', '？']

def split_into_micro_rounds(text: str, sentences_per_micro_turn: int = 1) -> Tuple[List[str], str]:
    """
    Split text on sentence-ending characters, group by sentences_per_micro_turn,
    and prune any incomplete trailing text.
    Avoids splitting inside triple-backtick code blocks.
    """
    # Extract code blocks and replace with placeholders
    code_blocks = []
    def _replace_code_block(match):
        code_blocks.append(match.group(0))
        return f"\x00CODE_BLOCK_{len(code_blocks)-1}\x00"

    text_no_code = re.sub(r'```[\s\S]*?```', _replace_code_block, text)

    # Sentence-split only the non-code portions
    pattern = '([' + re.escape(''.join(HOGWILD_END_CHARS)) + '])'
    parts = re.split(pattern, text_no_code)

    sentences = []
    buf = ""
    for p in parts:
        buf += p
        if p in HOGWILD_END_CHARS:
            sentences.append(buf.strip())
            buf = ""

    # Keep the incomplete tail if it has text
    tail = buf.strip()

    # Group sentences into micro-turns
    micro = []
    for i in range(0, len(sentences), sentences_per_micro_turn):
        micro.append(" ".join(sentences[i:i + sentences_per_micro_turn]))

    # Restore code blocks
    for idx, block in enumerate(code_blocks):
        placeholder = f"\x00CODE_BLOCK_{idx}\x00"
        micro = [m.replace(placeholder, block) for m in micro]
        tail = tail.replace(placeholder, block)

    return micro, tail


def compute_ngram_overlap(text_a: str, text_b: str, n: int = 3) -> float:
    """Compute n-gram overlap (Jaccard similarity) between two texts."""
    words_a = text_a.lower().split()
    words_b = text_b.lower().split()
    if len(words_a) < n or len(words_b) < n:
        return 0.0
    ngrams_a = set(tuple(words_a[i:i+n]) for i in range(len(words_a) - n + 1))
    ngrams_b = set(tuple(words_b[i:i+n]) for i in range(len(words_b) - n + 1))
    if not ngrams_a or not ngrams_b:
        return 0.0
    intersection = ngrams_a & ngrams_b
    union = ngrams_a | ngrams_b
    return len(intersection) / len(union)


def extract_text_from_model_response(response) -> str:
    if isinstance(response, list):
        # If response is a list of dictionaries, extract text from first item
        if response and isinstance(response[0], dict) and 'text' in response[0]:
            return response[0]['text']
        else:
            return str(response)
    elif isinstance(response, dict):
        if response and 'text' in response:
            return response['text']
        else:
            return str(response)
    else:
        return str(response)

# ---------------------------------------------------------------------------
# ⬇️ Main algorithm class
# ---------------------------------------------------------------------------

class FewWordsOrchestrator:
    """Concrete implementation that follows the *exact* spec semantics."""

    def __init__(
        self,
        config: FewWordsOrcheConfig,
        thinker_model: Any,
        orchestrator_model: Any,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = config
        self.thinker_model = thinker_model
        self.orchestrator_model = orchestrator_model
        self.log = logger or logging.getLogger(__name__)
        self.log.setLevel(level=logging.DEBUG)
        self.state = RoundState()
        self.chat = Chat(num_thinkers=config.num_thinkers)

        self.state.orchestrator_msgs.append(dict(role="system", content=self.cfg.orchestrator_system_prompt))
        
        assistant_prefill_valid_model_names = {"qwen/qwen3-30b-a3b", "llama4-scout-17b-16e-instruct", "qwen3-30b-a3b"}
        if (not isinstance(self.thinker_model, SGLangBase) and self.thinker_model.name not in assistant_prefill_valid_model_names) and config.use_prefill_logic:
            raise KeyError(f"'use_prefill_logic' arg only works with sglang model and {assistant_prefill_valid_model_names} models.")
        
        self.evaluators = get_reward_funcs(RewardArguments())

    # ------------------------------------------------------------------
    # 🧠 Thinker and Orchestrator helpers
    # ------------------------------------------------------------------

    async def _query_thinker(self, messages: List[Dict[str, str]],
                             max_new_tokens: int = 256,
                             use_prefill_logic: bool = False,
                             stage_name: str = "") -> str:
        """Wrapper so we can replace with real model easily later."""
        retries = 10
        out_tokens = max_new_tokens + 1
        while retries > 0 and out_tokens > max_new_tokens:
            resp, stat = await self.thinker_model.query_response(
                messages,
                max_completion_tokens=max_new_tokens,
                continue_final_message=use_prefill_logic,    # TODO: this is for self-hosted models like sglang or vllm
                continue_with_empty_reply=use_prefill_logic  # NOTE: when using prefill logic, a thinker may finish its response early.
            )
            out_tokens = stat['out_tokens']
            if out_tokens > max_new_tokens:
                self.log.info(f"({retries}) Number of output tokens larger than specified - {out_tokens} > {max_new_tokens} - from {stat['provider']}.")
            retries -= 1

        if stat is not None:
            for s in ['in_tokens', 'out_tokens', 'time_taken']:
                num = stat[s]
                self.state.stage_costs[stage_name][s] += float(num)
        return extract_text_from_model_response(resp)

    async def _query_orchestrator(self, 
                                  messages: List[Dict[str, str]],
                                  stage_name: str = "",
                                  max_new_tokens: int = 1024) -> str:
        """Wrapper so we can replace with real model easily later."""
        retries = 10
        out_tokens = max_new_tokens + 1
        while retries > 0 and out_tokens > max_new_tokens:
            resp, stat = await self.orchestrator_model.query_response(
                messages,
                max_completion_tokens=max_new_tokens,
            )
            out_tokens = stat['out_tokens']
            if out_tokens > max_new_tokens:
                self.log.info(f"({retries}) Number of output tokens larger than specified - {out_tokens} > {max_new_tokens} - from {stat['provider']}.")
            retries -= 1

        if stat is not None:
            for s in ['in_tokens', 'out_tokens', 'time_taken']:
                num = stat[s]
                self.state.stage_costs[stage_name][s] += float(num)
        return extract_text_from_model_response(resp)

    async def _extract_current_and_other_thinker_opinions(self,
                                                          cur_idx, 
                                                          other_tag="edited_response_of_thinker",
                                                          cur_tag="your_edited_response_as_thinker",
                                                          default_idx=-1) -> Tuple[str, str]:
        other_thinker_opinions = "\n".join(
            f"<{other_tag}_{j+1}>\n{self.state.edited_conts[j][default_idx]}\n</{other_tag}_{j+1}>"
            for j in range(self.cfg.num_thinkers) if j != cur_idx
        )
        current_thinker_opinion = f"<{cur_tag}_{cur_idx+1}>\n{self.state.edited_conts[cur_idx][default_idx]}\n</{cur_tag}_{cur_idx+1}>\n"

        return (current_thinker_opinion, other_thinker_opinions)

    def _get_thinker_system_prompt(self, thinker_idx: int) -> str:
        """Format the system prompt with per-thinker identity placeholders."""
        prompt = self.cfg.thinker_system_prompt
        prompt = prompt.replace("{num_thinkers}", str(self.cfg.num_thinkers))
        prompt = prompt.replace("{thinker_id}", str(thinker_idx + 1))
        return prompt

    # ------------------------------------------------------------------
    # V2 micro-round & workspace helpers
    # ------------------------------------------------------------------

    async def _step_micro_rounds(self, round_k: int) -> None:
        """Process edited traces into round_traces, micro_rounds, and tails for V2."""
        for idx in range(self.cfg.num_thinkers):
            if idx not in self.state.edited_conts or not self.state.edited_conts[idx]:
                continue
            reply = self.state.edited_conts[idx][-1]
            self.state.round_traces[round_k][idx] = reply
            micro, tail = split_into_micro_rounds(
                reply, sentences_per_micro_turn=self.cfg.sentences_per_micro_turn
            )
            self.state.micro_rounds[round_k][idx] = micro
            self.state.tails[round_k][idx] = tail

    def _build_interleaved_workspace(self, cur_idx: int, cur_round: int) -> str:
        """Build the V2 three-section workspace: past, recent, and current."""
        recent_start = max(0, cur_round - self.cfg.recent_workspace_rounds)

        # Past workspace: micro-rounds interleaved round-robin
        past_lines = []
        for r in range(0, recent_start):
            all_micros = {t: self.state.micro_rounds.get(r, {}).get(t, [])
                          for t in range(self.cfg.num_thinkers)}
            max_micros = max((len(v) for v in all_micros.values()), default=0)
            for m_idx in range(max_micros):
                for t_idx in range(self.cfg.num_thinkers):
                    if m_idx < len(all_micros[t_idx]):
                        past_lines.append(
                            f"thinker {t_idx+1}[{r}.{m_idx}]: {all_micros[t_idx][m_idx]}")
        past_workspace = "\n".join(past_lines)

        # Recent workspace: micro-rounds interleaved round-robin
        recent_lines = []
        for r in range(recent_start, cur_round):
            all_micros = {t: self.state.micro_rounds.get(r, {}).get(t, [])
                          for t in range(self.cfg.num_thinkers)}
            max_micros = max((len(v) for v in all_micros.values()), default=0)
            for m_idx in range(max_micros):
                for t_idx in range(self.cfg.num_thinkers):
                    if m_idx < len(all_micros[t_idx]):
                        recent_lines.append(
                            f"thinker {t_idx+1}[{r}.{m_idx}]: {all_micros[t_idx][m_idx]}")
        recent_workspace = "\n".join(recent_lines)

        # Current thinker workspace: incomplete tail from previous round as continuation seed
        if self.cfg.keep_incomplete_tail:
            continuation = self.state.tails.get(cur_round - 1, {}).get(cur_idx, "")
        else:
            continuation = ""

        # Inject inner voice
        adapted_inner = self.state.adapted_inner.get(cur_idx, [])
        inner_voice_text = adapted_inner[-1] if adapted_inner else "I will continue my thinking process."

        is_last_round = (cur_round >= self.cfg.num_rounds)
        if is_last_round:
            inner_voice = f"<thinker {cur_idx+1} inner voice> I must complete my final thought now and provide my final answer. </thinker {cur_idx+1} inner voice>\n\n"
        else:
            inner_voice = f"<thinker {cur_idx+1} inner voice> {inner_voice_text} </thinker {cur_idx+1} inner voice>\n\n"

        current_workspace = f"{inner_voice}thinker {cur_idx+1}[{cur_round}]: {continuation}"

        sections = []
        if past_workspace:
            sections.append(f"---thinker past workspace---\n{past_workspace}")
        if recent_workspace:
            sections.append(f"---thinker recent workspace---\n{recent_workspace}")
        sections.append(f"---current thinker workspace---\n{current_workspace}")
        return "\n\n".join(sections)

    def _step_redundancy_check(self) -> List[float]:
        """Compute pairwise N-gram overlap redundancy scores for each thinker."""
        scores = []
        for idx in range(self.cfg.num_thinkers):
            if idx not in self.state.group_traces or not self.state.group_traces[idx]:
                scores.append(0.0)
                continue
            cur_text = self.state.group_traces[idx][-1]
            overlaps = []
            for j in range(self.cfg.num_thinkers):
                if j == idx:
                    continue
                if j not in self.state.group_traces or not self.state.group_traces[j]:
                    continue
                other_text = self.state.group_traces[j][-1]
                overlaps.append(compute_ngram_overlap(cur_text, other_text))
            scores.append(max(overlaps) if overlaps else 0.0)
        return scores

    # ------------------------------------------------------------------
    # 🔄 Algorithm steps (each mirrors a block in the spec) -------------
    # ------------------------------------------------------------------

    async def _step_thinker_initial(self, question: str, round_k: int) -> None:
        for idx in range(self.cfg.num_thinkers):
            # content = (
            #     f"Round {round_k} – initial generation step\n"
            #     f"<question>\n{question}</question>\n\n"
            #     f"{self.cfg.thinker_initial_instruction}"
            # )

            # if self.cfg.use_orchestrator_initial_select:
            # For initial generation, there are no previous responses from other thinkers
            # We only have the implemented inner voice from the previous steps
            inner_voice = self.state.tat_texts[idx][-1]
            inner_voice_adapt = self.state.adapted_inner[idx][-1]
            if self.cfg.use_thinker_adapt_gen_mode or self.cfg.use_orche_csa_mode:
                content = (
                    f"Round {round_k} – initial generation step\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"You are thinker {idx+1}. This is the first round of the group thinking session.\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    # f"Your current inner voice:\n<current_inner_voice>\n{inner_voice}\n</current_inner_voice>\n"
                    f"Your current inner voice:\n<inner_voice>\n{inner_voice_adapt}\n</inner_voice>\n"
                    f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                    f"{self.cfg.thinker_adapt_gen_mode_initial_gen_w_tat_instruction}"
                )
            else:
                inner_voice_impl = self.state.implemented_inner[idx][-1]
                content = (
                    f"Round {round_k} – initial generation step\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"You are thinker {idx+1}. This is the first round of the group thinking session.\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    # f"Your current inner voice:\n<current_inner_voice>\n{inner_voice}\n</current_inner_voice>\n"
                    # f"Your adapted inner voice:\n<adapted_inner_voice>\n{inner_voice_adapt}\n</adapted_inner_voice>\n"
                    f"Your current inner voice:\n<inner_voice>\n{inner_voice_impl}\n</inner_voice>\n"
                    f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                    f"{self.cfg.thinker_initial_gen_w_tat_instruction}"
                )
                              
            messages = [dict(role="system", content=self._get_thinker_system_prompt(idx)),
                        dict(role="user", content=content)
            ]
            self.state.thinker_msgs[idx].extend(copy.deepcopy(messages))
            if self.cfg.use_prefill_logic: # HACK: only qwen3-30B-A3B can do prefill atm. So using orche to do initial gen
                reply = await self._query_orchestrator(messages, stage_name="step_thinker_init", max_new_tokens=self.cfg.thinker_max_tokens)
            else:
                reply = await self._query_thinker(messages, self.cfg.thinker_max_tokens, stage_name="step_thinker_init")
            self.state.thinker_msgs[idx].append({"role": "assistant", "content": reply})

            # Save traces ------------------------------------------------
            self.state.raw_generations[idx].append(reply)
            self.state.group_traces[idx].append(reply)

            # Log to chat
            self.chat.add_message_from_string(
                role="user",
                content=content,
                timestep=round_k,
                recipient=f"thinker_{idx+1}_gen"
            )
            self.chat.add_message_from_string(
                role=f"thinker_{idx+1}_gen",
                content=reply,
                timestep=round_k,
                recipient="all"
            )

    async def _step_thinker_gen(self, question: str, round_k: int) -> None:
        for idx in range(self.cfg.num_thinkers):
            # V2 workspace path: use interleaved workspace when micro_rounds data exists
            has_micro_rounds = bool(self.state.micro_rounds)
            if has_micro_rounds:
                workspace = self._build_interleaved_workspace(idx, round_k)
                content = (
                    f"Round {round_k}\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"{workspace}\n\n"
                    f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                    f"Continue your thinking from where you left off. Build on the workspace context above."
                )
            else:
                # Legacy V1 path: flat opinion extraction
                current_thinker_opinion, other_thinker_opinions = await self._extract_current_and_other_thinker_opinions(idx)
                inner_voice = self.state.tat_texts[idx][-1]
                inner_voice_adapt = self.state.adapted_inner[idx][-1]
                if self.cfg.use_thinker_adapt_gen_mode or self.cfg.use_orche_csa_mode:
                    content =  (
                        f"Round {round_k}\n"
                        f"<question>\n{question}\n</question>\n\n"
                        f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                        f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                        f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                        f"Your current inner voice:\n<inner_voice>\n{inner_voice_adapt}\n</inner_voice>\n"
                        f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                        f"{self.cfg.thinker_adapt_gen_mode_gen_instruction}"
                    )
                    if self.cfg.use_prefill_logic:
                        content =  (
                            f"Round {round_k}\n"
                            f"<question>\n{question}\n</question>\n\n"
                            f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                            f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                            f"You are thinker {idx+1}."
                            f"Your current inner voice:\n<inner_voice>\n{inner_voice_adapt}\n</inner_voice>\n"
                            f"{self.cfg.thinker_adapt_gen_mode_prefill_gen_instruction}"
                        )
                else:
                    inner_voice_impl = self.state.implemented_inner[idx][-1]
                    content =  (
                            f"Round {round_k}\n"
                            f"<question>\n{question}\n</question>\n\n"
                            f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                            f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                            f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                            f"Your current inner voice:\n<inner_voice>\n{inner_voice_impl}\n</inner_voice>\n"
                            f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                            f"{self.cfg.thinker_gen_instruction}"
                        )
                    if self.cfg.use_prefill_logic:
                        content =  (
                                f"Round {round_k}\n"
                                f"<question>\n{question}\n</question>\n\n"
                                f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                                f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                                f"You are thinker {idx+1}."
                                f"Your current inner voice:\n<inner_voice>\n{inner_voice_impl}\n</inner_voice>\n"
                                f"{self.cfg.thinker_prefill_gen_instruction}"
                            )
                    
            user_msg = dict(role="user", content=content)
            # input_messages = self.state.thinker_msgs[idx]
            # if self.cfg.atomic_message_round:
            input_messages = [dict(role="system", content=self._get_thinker_system_prompt(idx)),
                                dict(role="user", content=content)]
            if self.cfg.use_prefill_logic:
                current_thinker_response_so_far = self.state.edited_conts[idx][-1]
                input_messages.append(dict(role="assistant", content=current_thinker_response_so_far))
            
            self.state.thinker_msgs[idx].append(user_msg)
            reply = await self._query_thinker(input_messages, self.cfg.thinker_max_tokens, self.cfg.use_prefill_logic, stage_name="step_thinker_gen")
            
            if self.cfg.use_prefill_logic:
                self.state.thinker_msgs[idx].append({"role": "assistant", "content": f"{current_thinker_response_so_far}\n\n{'-'*40 + 'New continuation' + '-'*40}\n\n{reply}"})
            else:
                self.state.thinker_msgs[idx].append({"role": "assistant", "content": reply})

            # Save traces ------------------------------------------------
            self.state.raw_generations[idx].append(reply)
            self.state.group_traces[idx].append(f"{self.state.edited_conts[idx][-1]} {reply}")
            self.log.debug("T%d‑R%d gen → %s…", idx + 1, round_k, reply[:60])
            # Log to chat
            self.chat.add_message_from_string(
                role=f"user",
                content=content,
                timestep=round_k,
                recipient=f"thinker_{idx+1}_gen"
            )
            self.chat.add_message_from_string(
                role=f"thinker_{idx+1}_gen",
                content=reply,
                timestep=round_k,
                recipient="all"
            )

    async def _step_thinker_ans_gen(self, question: str, round_k: int) -> None:
        # Build *opinions* string excluding this thinker -----------------
        # edited_payload = "\n".join(
        #     f"<thinker_{idx+1}_response>\n{txts[-1]}\n</thinker_{idx+1}_response>" for idx, txts in self.state.edited_conts.items()
        # )
        edited_payload = "\n".join(
            f"<thinker_{idx+1}_response>\n{txts[-1]}\n</thinker_{idx+1}_response>" for idx, txts in self.state.group_traces.items()
        )
        content =  (
            f"Round {round_k}\n"
            f"<question>\n{question}\n</question>\n\n"
            f"There are {self.cfg.num_thinkers} thinkers in this session.\n\n"
            f"Here are what thinkers have responded to the question:\n{edited_payload}\n\n"
            f"{self.cfg.thinker_ans_gen_instruction}"
        )
        
        user_msg = dict(role="user", content=content)
        self.state.thinker_ans_msgs.append(user_msg)
        # input_messages = self.state.thinker_ans_msgs
        # if self.cfg.atomic_message_round:
        input_messages = [dict(role="system", content=self._get_thinker_system_prompt(0)),
                            dict(role="user", content=content)]
        reply = await self._query_thinker(input_messages, self.cfg.thinker_ans_max_tokens, stage_name="step_thinker_ans_gen")
            
        self.state.thinker_ans_msgs.append({"role": "assistant", "content": reply})

        # Save traces ------------------------------------------------
        self.state.group_ans_traces.append(reply)
        # Log to chat
        self.chat.add_message_from_string(
            role=f"user",
            content=content,
            timestep=round_k,
            recipient=f"thinker_ans_gen"
        )
        self.chat.add_message_from_string(
            role=f"thinker_ans_gen",
            content=reply,
            timestep=round_k,
            recipient="all"
        )


    async def _step_orchestrator_turn_ans_eval(self, question: str, ref: str, gold: str, k: int) -> int:
        gt_turn_ans = self.state.group_ans_traces[-1]
        content = (
                    f"Round {k}\n<question>\n{question}</question>\n"
                    f"<refernece_answer>\n{ref}</reference_answer>\n"
                    f"<golden_answer>\n{gold}</golden_answer>\n\n"
                    f"Below is the final answer synthesized from all the thinker's traces:\n<final_ans>{gt_turn_ans}</final_ans>\n\n"
                    f"{self.cfg.orchestrator_turn_ans_eval_instruction}"
                )
        if self.cfg.use_open_ended_mode:
            content = (
                    f"Round {k}\n<question>\n{question}</question>\n"
                    f"Below is the final answer synthesized from all the thinker's traces:\n<final_ans>{gt_turn_ans}</final_ans>\n\n"
                    f"{self.cfg.orchestrator_turn_ans_eval_instruction}"
                )
        self.state.orchestrator_turn_ans_eval_msgs.append(dict(role="user", content=content))
        # input_messages = self.state.orchestrator_turn_ans_eval_msgs
        # if self.cfg.atomic_message_round:
        input_messages = [dict(role="system", content=self.cfg.orchestrator_system_prompt),
                            dict(role="user", content=content)]

        reply_text = await self._query_orchestrator(input_messages, stage_name="step_orche_turn_ans_eval", max_new_tokens=self.cfg.orchestrator_max_tokens)
        self.state.orchestrator_turn_ans_eval_msgs.append({"role": "assistant", "content": reply_text})
        self.state.orche_turn_eval_traces.append(reply_text)
        # Log to chat
        self.chat.add_message_from_string(
            role="user",
            content=content,
            timestep=k,
            recipient="orchestrator_turn_ans_eval"
        )
        self.chat.add_message_from_string(
            role="orchestrator_turn_ans_eval",
            content=reply_text,
            timestep=k,
            recipient="all"
        )


    # ➊ Tag last‑M‑words ---------------------------------------------------
    async def _step_tag(self) -> None:
        self.state.tagged_conts = [
            tag_text(traces[-1],
                     m_last_words=self.cfg.edit_last_m_words,
                     j_every_words=self.cfg.tag_every_j_words)
            for i, traces in self.state.group_traces.items()
        ]

    # ➋ Orchestrator chooses chop point -----------------------------------
    async def _step_orchestrator_chop(self, question: str, ref: str, gold: str, k: int) -> int:
        concatenated = "\n".join(
            f"<tagged_response_of_thinker_{idx+1}>\n{txt}\n</tagged_response_of_thinker_{idx+1}>" for idx, txt in enumerate(self.state.tagged_conts)
        )
        content = (
                    f"Round {k}\n<question>\n{question}</question>\n"
                    f"<refernece_answer>\n{ref}</reference_answer>\n"
                    f"<golden_answer>\n{gold}</golden_answer>\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"Here are thinkers' responses:\n{concatenated}\n\n"
                    f"{self.cfg.orchestrator_chop_instruction}"
                )
        if self.cfg.use_open_ended_mode:
            content = (
                    f"Round {k}\n<question>\n{question}</question>\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"Here are thinkers' responses:\n{concatenated}\n\n"
                    f"{self.cfg.orchestrator_chop_instruction}"
                )
        self.state.orchestrator_msgs.append(dict(role="user", content=content))
        
        # input_messages = self.state.orchestrator_msgs
        # if self.cfg.atomic_message_round:
        input_messages = [dict(role="system", content=self.cfg.orchestrator_system_prompt),
                            dict(role="user", content=content)]

        reply_text = await self._query_orchestrator(input_messages, stage_name="step_orche_chop", max_new_tokens=self.cfg.orchestrator_max_tokens)
        self.state.orchestrator_msgs.append({"role": "assistant", "content": reply_text})
        # chop_box = extract_single_box(reply_text, default=0)
        # chop_box = extract_terminate_at_box(reply_text, default=0)
        chop_box = extract_terminate_point(reply_text, default=0)
        self.state.chop_points.append(chop_box)
        self.log.debug("Orchestrator chose chop %d", chop_box)
        # Log to chat
        self.chat.add_message_from_string(
            role="user",
            content=content,
            timestep=k,
            recipient="orchestrator_chop"
        )
        self.chat.add_message_from_string(
            role="orchestrator_chop",
            content=reply_text,
            timestep=k,
            recipient="all"
        )
        return chop_box

    # ➌ Edit continuations --------------------------------------------------
    async def _step_edit(self, chop_box: int) -> None:
        for i, t in enumerate(self.state.tagged_conts):
            self.state.edited_conts[i].append(edit_by_chop(t, chop_box))
        # self.state.edited_conts = [edit_by_chop(t, chop_box) for t in self.state.tagged_conts]

    # ➍ Orchestrator selects TAT prompts -----------------------------------
    async def _step_orchestrator_tat(self, question: str, ref: str, gold: str, k: int) -> None:
        recipient="orchestrator_select"
        tat_prompts = self.cfg.thinking_about_thinking_prompts
        # if k == 0 and self.cfg.use_orchestrator_initial_select:
        if k == 0:
            tat_prompts = self.cfg.thinking_about_thinking_initial_prompts
        thinking_about_thinking_prompts_str = "\n".join(f"{i}: {p}" for i, p in enumerate(tat_prompts))
        # if k ==0 and self.cfg.use_orchestrator_initial_select:
        if k ==0:
            content = (
                f"Round {k}\n Orchestrator selects initial thinking about thinking prompts for each thinker"
                f"<question>\n{question}\n</question>\n\n"
                f"<refernece_answer>\n{ref}</reference_answer>\n"
                f"<golden_answer>\n{gold}</golden_answer>\n"
                f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                f"{self.cfg.orchestrator_initial_select_instruction}"
            )
            if self.cfg.use_open_ended_mode:
                content = (
                    f"Round {k}\n Orchestrator selects initial thinking about thinking prompts for each thinker"
                    f"<question>\n{question}\n</question>\n\n"
                    f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"{self.cfg.orchestrator_initial_select_instruction}"
                )
        else:
            # Gather tat_id history for each thinker
            tat_id_history_str = "\n".join(
                (
                    f"<thinker_{i+1}_thinking_about_thinking_history>\n"
                    f"{', '.join(list(map(str, self.state.tat_ids[i])))}\n"
                    f"</thinker_{i+1}_thinking_about_thinking_history>"
                )
                for i in range(self.cfg.num_thinkers)
            )
            edited_payload = "\n".join(
                f"<edited_response_of_thinker_{idx+1}>\n{txts[-1]}\n</edited_response_of_thinker_{idx+1}>" for idx, txts in self.state.edited_conts.items()
            )
            content = (
                f"Round {k}\n"
                f"<question>\n{question}\n</question>\n\n"
                f"<refernece_answer>\n{ref}</reference_answer>\n"
                f"<golden_answer>\n{gold}</golden_answer>\n"
                f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                # f"{tat_id_history_str}\n"
                f"All the past responses from thinkers:\n{edited_payload}\n\n"
                f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                f"{self.cfg.orchestrator_select_instruction}"
            )
            if self.cfg.use_open_ended_mode:
                content = (
                    f"Round {k}\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    # f"{tat_id_history_str}\n"
                    f"All the past responses from thinkers:\n{edited_payload}\n\n"
                    f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                    f"{self.cfg.orchestrator_select_instruction}"
                )

        self.state.orchestrator_msgs.append(dict(role="user", content=content))
        # input_messages = self.state.orchestrator_msgs
        # if self.cfg.atomic_message_round:
        input_messages = [dict(role="system", content=self.cfg.orchestrator_system_prompt),
                            dict(role="user", content=content)]
        reply_text = await self._query_orchestrator(input_messages, stage_name="step_orche_tat", max_new_tokens=self.cfg.orchestrator_max_tokens)
        self.state.orchestrator_msgs.append({"role": "assistant", "content": reply_text})

        tat_ids = extract_box_ids(reply_text, self.cfg.num_thinkers, len(tat_prompts))
        advice_texts = extract_advice_texts(reply_text, self.cfg.num_thinkers)
        for i, tat_id in enumerate(tat_ids):
            self.state.tat_ids[i].append(tat_id)
            self.state.tat_texts[i].append(tat_prompts[tat_id])
            self.state.orche_advice_texts[i].append(advice_texts[i])
        self.log.debug("Orchestrator selected TAT ids %s", tat_ids)
        # Log to chat
        self.chat.add_message_from_string(
            role="user",
            content=content,
            timestep=k,
            recipient=recipient
        )
        self.chat.add_message_from_string(
            role=recipient,
            content=reply_text,
            timestep=k,
            recipient="all"
        )

    # ➎ Thinker *adapt* step ----------------------------------------------
    async def _step_thinker_adapt(self, question: str, k: int) -> None:
        for idx in range(self.cfg.num_thinkers):
            recipient=f"thinker_{idx+1}_adapt"
            # if k == 0 and self.cfg.use_orchestrator_initial_select:
            if k == 0:
                content = (
                    f"Round {k} – thinker {idx+1} adapts inner‑voice step\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this collaborative session.\n\n"
                    f"You are thinker {idx + 1}.\n\n"
                    f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                    f"Your current inner voice:\n<current_inner_voice>\n{self.state.tat_texts[idx][-1]}\n</current_inner_voice>\n"
                    f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                    f"{self.cfg.thinker_initial_adapt_tat_instruction}"
                )
                if self.cfg.use_thinker_adapt_gen_mode:
                    content = (
                        f"Round {k} – thinker {idx+1} adapts inner‑voice step\n"
                        f"<question>\n{question}\n</question>\n\n"
                        f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this collaborative session.\n\n"
                        f"You are thinker {idx + 1}.\n\n"
                        f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                        f"Your current inner voice:\n<current_inner_voice>\n{self.state.tat_texts[idx][-1]}\n</current_inner_voice>\n"
                        f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                        f"{self.cfg.thinker_adapt_gen_mode_initial_adapt_tat_instruction}"
                    )

            else:
                current_thinker_opinion, other_thinker_opinions = await self._extract_current_and_other_thinker_opinions(idx)
                content = (
                    f"Round {k} – thinker {idx+1} adapts inner‑voice step\n"
                    f"<question>\n{question}\n</question>\n\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this collaborative session.\n\n"
                    f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                    f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                    f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                    f"Your current inner voice:\n<current_inner_voice>\n{self.state.tat_texts[idx][-1]}\n</current_inner_voice>\n"
                    f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                    f"{self.cfg.thinker_adapt_instruction}"
                )
                if self.cfg.use_thinker_adapt_gen_mode:
                    content = (
                        f"Round {k} – thinker {idx+1} adapts inner‑voice step\n"
                        f"<question>\n{question}\n</question>\n\n"
                        f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this collaborative session.\n\n"
                        f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                        f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                        f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                        f"Your current inner voice:\n<current_inner_voice>\n{self.state.tat_texts[idx][-1]}\n</current_inner_voice>\n"
                        f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                        f"{self.cfg.thinker_adapt_gen_mode_adapt_instruction}"
                    )


            user_msg = dict(role="user", content=content)
            self.state.thinker_msgs[idx].append(user_msg)
            # input_messages = self.state.thinker_msgs[idx]
            # if self.cfg.atomic_message_round:
            input_messages = [dict(role="system", content=self._get_thinker_system_prompt(idx)),
                                dict(role="user", content=content)]
            if self.cfg.use_prefill_logic:  # HACK: only qwen3-30B-A3B can do prefill atm. So using orche to do adaptation
                reply = await self._query_orchestrator(input_messages, stage_name="step_thinker_adapt", max_new_tokens=self.cfg.orchestrator_max_tokens)
            else:
                reply = await self._query_thinker(input_messages, self.cfg.thinker_adapt_max_tokens, stage_name="step_thinker_adapt")
            self.state.thinker_msgs[idx].append({"role": "assistant", "content": reply})
            self.state.adapted_inner[idx].append(extract_adapted_inner_voice_text(reply, 1))  # store last only
            # Log to chat
            
            self.chat.add_message_from_string(
                role="user",
                content=content,
                timestep=k,
                recipient=recipient
            )
            self.chat.add_message_from_string(
                role=recipient,
                content=reply,
                timestep=k,
                recipient="all"
            )

    # ➏ Thinker *implementation* step --------------------------------------
    async def _step_thinker_impl(self, question: str, k: int) -> None:
        for idx in range(self.cfg.num_thinkers):
            recipient=f"thinker_{idx+1}_impl"
            # if k == 0 and self.cfg.use_orchestrator_initial_select:
            if k == 0:
                    content = (
                        f"Round {k} – thinker {idx+1} implement inner‑voice step\n"
                        f"<question>\n{question}\n</question>\n\n"
                        f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                        f"You are thinker {idx + 1}.\n\n"
                        f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                        f"Your current inner voice:\n<current_inner_voice>\n{self.state.tat_texts[idx][-1]}\n</current_inner_voice>\n"
                        f"Your adapted inner voice:\n<adapted_inner_voice>\n{self.state.adapted_inner[idx][-1]}\n</adapted_inner_voice>\n"
                        f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                        f"{self.cfg.thinker_initial_impl_tat_instruction}"
                    )
                    # recipient=f"thinker_{idx+1}_initial_impl"
            else:
                current_thinker_opinion, other_thinker_opinions = await self._extract_current_and_other_thinker_opinions(idx)
                # content = (
                #         f"Round {k} – implement inner‑voice step\n"
                #         # f"<question>\n{question}\n</question>\n\n"
                #         # f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                #         # f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                #         # f"<orchestrator_advice>\nOrchestrator advice:\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                #         f"You are thinker {idx + 1}.\n\n"
                #         f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                #         f"Your adapted inner voice:\n<adapted_inner_voice>\n{self.state.adapted_inner[idx][-1]}\n</adapted_inner_voice>\n"
                #         f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                #         f"{self.cfg.thinker_impl_instruction}"
                # )
                # if self.cfg.atomic_message_round:
                content = (
                        f"Round {k} – implement inner‑voice step\n"
                        f"<question>\n{question}\n</question>\n\n"
                        f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                        f"Here is what other thinker have responded:\n{other_thinker_opinions}\n\n"
                        f"You are thinker {idx+1}. Here is what you have responded:\n{current_thinker_opinion}\n\n"
                        f"Orchestrator advice:\n<orchestrator_advice>\n{self.state.orche_advice_texts[idx][-1]}\n</orchestrator_advice>\n"
                        f"Your adapted inner voice:\n<adapted_inner_voice>\n{self.state.adapted_inner[idx][-1]}\n</adapted_inner_voice>\n"
                        f"<max_number_of_words>\n{self.cfg.thinker_max_tokens}\n</max_number_of_words>\n\n"
                        f"{self.cfg.thinker_impl_instruction}"
                    )
                    
            
            user_msg =dict(role="user", content=content)
            self.state.thinker_msgs[idx].append(user_msg)
            # input_messages = self.state.thinker_msgs[idx]
            # if self.cfg.atomic_message_round:
            input_messages = [dict(role="system", content=self._get_thinker_system_prompt(idx)),
                                dict(role="user", content=content)]
            if self.cfg.use_prefill_logic:
                reply = await self._query_orchestrator(input_messages, stage_name="step_thinker_impl", max_new_tokens=self.cfg.orchestrator_max_tokens)
            else:
                reply = await self._query_thinker(input_messages, self.cfg.thinker_impl_max_tokens, stage_name="step_thinker_impl")
            self.state.thinker_msgs[idx].append({"role": "assistant", "content": reply})
            self.state.implemented_inner[idx].append(extract_impl_inner_voice_text(reply, 1))
            # Log to chat
            self.chat.add_message_from_string(
                role="user",
                content=content,
                timestep=k,
                recipient=recipient
            )
            self.chat.add_message_from_string(
                role=recipient,
                content=reply,
                timestep=k,
                recipient="all"
            )

    # ➐ Window reduction ----------------------------------------------------
    async def _reduce_context(self):
        if len(self.state.thinker_msgs[0]) <= self.cfg.message_window * 3 * 2 + 1:
            return  # Nothing to prune yet
        for idx in range(self.cfg.num_thinkers):
            keep = [self.state.thinker_msgs[idx][0]]  # keep first system
            if self.cfg.message_window:
                keep.extend(self.state.thinker_msgs[idx][-3 * 2 * self.cfg.message_window :])
            self.state.thinker_msgs[idx] = copy.deepcopy(keep)
        keep_orch = [self.state.orchestrator_msgs[0]] if self.state.orchestrator_msgs else []
        if self.cfg.message_window:
            keep_orch.extend(self.state.orchestrator_msgs[-2 * 2 * self.cfg.message_window :])
        self.state.orchestrator_msgs = copy.deepcopy(keep_orch)


    # 8 Orchestrator judges group think step --------------------------------------
    @staticmethod
    def construct_judge_input_messages(round_k,
                                       question, 
                                       ref, 
                                       gold, 
                                       orchestrator_system_prompt,
                                       orchestrator_judge_instruction,
                                       num_thinkers, 
                                       thinker_id, 
                                       thinker_trace, 
                                       thinker_inner_voice = None, 
                                       thinker_adapt_inner_voice = None):
        content = (
                f"Round {round_k} – Orchestrator as Judge to judge thinker {thinker_id}\n"
                f"<question>\n{question}</question>\n<refernece_answer>\n{ref}\n</reference_answer>\n<golden_answer>\n{gold}\n</golden_answer>\n\n"
                f"There are <number_of_thinkers>\n{num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
        )
        if thinker_inner_voice is not None:
            content += f"Here is what thinker {thinker_id}'s inner voice:\n<inner_voice>\n{thinker_inner_voice}\n</inner_voice>\n\n"
        if thinker_adapt_inner_voice is not None:
            content += f"Here is what thinker {thinker_id}'s adapted inner voice:\n<adapted_inner_voice>\n{thinker_adapt_inner_voice}\n</adapted_inner_voice>\n\n"
        
        content += (
                f"Here is what thinker {thinker_id} have previously responded:\n<trace_of_thinker_{thinker_id}>\n{thinker_trace}\n</trace_of_thinker_{thinker_id}>\n\n"
                f"{orchestrator_judge_instruction}\n\n"
                f"Now, you shall analyze, judge, and grade thinker {thinker_id}:\n"
            )
        input_msgs =[dict(role="system", content=orchestrator_system_prompt), dict(role="user", content=content)]
        return input_msgs
    
    
    async def _step_orche_judge_gt(self, question: str, ref: str, gold: str, k: int) -> None:
        if self.cfg.use_open_ended_mode:
            ref = ""
            gold = ""
        for idx in range(self.cfg.num_thinkers):
            thinker_trace = self.state.group_traces[idx][-1]
            thinker_inner_voice = self.state.tat_texts[idx][-1]
            thinker_adapt_inner_voice = self.state.adapted_inner[idx][-1]
            input_msgs = FewWordsOrchestrator.construct_judge_input_messages(round_k=k,
                                                                             question=question,
                                                                             ref=ref,
                                                                             gold=gold,
                                                                             orchestrator_system_prompt=self.cfg.orchestrator_system_prompt,
                                                                             orchestrator_judge_instruction=self.cfg.orchestrator_judge_instruction,
                                                                             num_thinkers=self.cfg.num_thinkers,
                                                                             thinker_id=idx + 1,
                                                                             thinker_trace=thinker_trace,
                                                                            #  thinker_inner_voice=thinker_inner_voice,
                                                                            #  thinker_adapt_inner_voice=thinker_adapt_inner_voice
                                                                             thinker_inner_voice=None,
                                                                             thinker_adapt_inner_voice=None
                                                                             )
            content = input_msgs[-1]['content']
            
            self.state.orchestrator_judge_msgs[k] = input_msgs
            reply = await self._query_orchestrator(input_msgs, stage_name="step_orche_judge", max_new_tokens=self.cfg.orchestrator_max_tokens)
            self.state.orchestrator_judge_msgs[k].append(dict(role="assistant", content=reply))
            self.state.judge_traces[idx][k] = reply
            # Log to chat
            self.chat.add_message_from_string(
                role="user",
                content=content,
                timestep=k,
                recipient=f"thinker_{idx+1}_orche_judge"
            )
            self.chat.add_message_from_string(
                role=f"thinker_{idx+1}_orche_judge",
                content=reply,
                timestep=k,
                recipient="all"
            )

    async def _step_evaluate_trace(self, question: str, ref: str, gold: str, k: int) -> None:
        # Handle stuff from the light weight scorer to score the correctness and repetition.
        if not self.cfg.use_open_ended_mode:
            completions = []
            solutions = [gold] * self.cfg.num_thinkers
            for idx in range(self.cfg.num_thinkers):
                thinker_trace = self.state.group_traces[idx][-1]
                completions.append([{"content": thinker_trace}])
            
            results = {eval_name: func(completions=completions, solution=solutions) for eval_name, func in self.evaluators.items()}
            
            for eval_name, eval_results in results.items():
                for idx, eval_score in enumerate(eval_results):
                    self.state.evaluations[eval_name][idx].append(eval_score)
        
        # Handle stuff from the judge_trace
        metric_names = ["golden_score", "ref_score", "collaborative", "referenceness", "repetition", "inner_voice_adherence"]
        if self.cfg.use_open_ended_mode:
            metric_names = ["collaborative", "referenceness", "repetition", "inner_voice_adherence"]
        for idx in range(self.cfg.num_thinkers):
            judge_traces = self.state.judge_traces[idx]
            for metric_name in metric_names:
                score = None
                if k in judge_traces:
                    score = extract_judge_score(judge_traces[k], default=-1, type=metric_name)
                self.state.evaluations[f"judge_{metric_name}"][idx].append(score)


    # ➋ Orchestrator chooses chop point -----------------------------------
    async def _step_orchestrator_chop_select_adapt(self, question: str, ref: str, gold: str, k: int):

        recipient="orchestrator_chop_select_adapt"
        # first term
        tat_prompts = self.cfg.thinking_about_thinking_initial_prompts if k == 0 else self.cfg.thinking_about_thinking_prompts
        thinking_about_thinking_prompts_str = "\n".join(f"{i}: {p}" for i, p in enumerate(tat_prompts))
        
        if k == 0:
            content = (
                f"Round {k}: Orchestrator selects thinking about thinking prompts; adapts inner voices\n"
                f"<question>\n{question}\n</question>\n"
                f"<refernece_answer>\n{ref}\n</reference_answer>\n"
                f"<golden_answer>\n{gold}\n</golden_answer>\n"
                f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                f"{self.cfg.orchestrator_initial_csa_instruction}"
            )
            if self.cfg.use_open_ended_mode:
                content = (
                    f"Round {k}: Orchestrator selects thinking about thinking prompts; adapts inner voices\n"
                    f"<question>\n{question}\n</question>\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                    f"{self.cfg.orchestrator_initial_csa_instruction}"
                )
        else:
            # Tag the responses
            await self._step_tag()
            concatenated = "\n".join(
                f"<tagged_response_of_thinker_{idx+1}>\n{txt}\n</tagged_response_of_thinker_{idx+1}>" for idx, txt in enumerate(self.state.tagged_conts)
            )

            # Compute redundancy heuristic if this is a check round
            redundancy_section = ""
            if k > 0 and self.cfg.redundancy_check_every_k_rounds > 0 and k % self.cfg.redundancy_check_every_k_rounds == 0:
                self._redundancy_scores = self._step_redundancy_check()
                redundancy_text = "\n".join(
                    f"Thinker {i+1} redundancy heuristic score: {score:.2f}"
                    for i, score in enumerate(self._redundancy_scores)
                )
                redundancy_section = (
                    f"\nRedundancy Heuristic Scores (0.0 to 1.0, Higher = more redundant/repetitive):\n"
                    f"<redundancy_scores>\n{redundancy_text}\n</redundancy_scores>\n\n"
                )
            else:
                self._redundancy_scores = [0.0] * self.cfg.num_thinkers

            content = (
                f"Round {k}: Orchestrator picks a rejction point; selects thinking about thinking prompts; adapts inner voices\n"
                f"<question>\n{question}\n</question>\n"
                f"<refernece_answer>\n{ref}\n</reference_answer>\n"
                f"<golden_answer>\n{gold}\n</golden_answer>\n"
                f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                f"All the responses from thinkers:\n{concatenated}\n\n"
                f"{redundancy_section}"
                f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                f"{self.cfg.orchestrator_csa_instruction}"
                )
            if self.cfg.use_open_ended_mode:
                content = (
                    f"Round {k}: Orchestrator picks a rejction point; selects thinking about thinking prompts; adapts inner voices\n"
                    f"<question>\n{question}\n</question>\n"
                    f"There are <number_of_thinkers>\n{self.cfg.num_thinkers}\n</number_of_thinkers> thinkers in this session.\n\n"
                    f"All the responses from thinkers:\n{concatenated}\n\n"
                    f"{redundancy_section}"
                    f"Thinking about thinking prompts:\n<thinking_about_thinking>\n{thinking_about_thinking_prompts_str}\n</thinking_about_thinking>\n\n"
                    f"{self.cfg.orchestrator_csa_instruction}"
                    )
        
        self.state.orchestrator_msgs.append(dict(role="user", content=content))
        
        input_messages = [dict(role="system", content=self.cfg.orchestrator_system_prompt),
                          dict(role="user", content=content)]

        max_tok_factor = 16
        if self.cfg.num_thinkers > 100:
            max_tok_factor = 32
        reply_text = await self._query_orchestrator(input_messages,
                                                    stage_name="step_orche_chop_select_adapt",
                                                    max_new_tokens=self.cfg.orchestrator_max_tokens * max_tok_factor)
        self.state.orchestrator_msgs.append({"role": "assistant", "content": reply_text})
        
        # Handle rejection points
        if k > 0:
            chop_box = extract_terminate_point(reply_text, default=0)
            self.state.chop_points.append(chop_box)
            # Edit
            await self._step_edit(chop_box)

        # Select
        tat_ids = extract_box_ids(reply_text, self.cfg.num_thinkers, len(tat_prompts))
        advice_texts = extract_advice_texts(reply_text, self.cfg.num_thinkers)
        for i, tat_id in enumerate(tat_ids):
            self.state.tat_ids[i].append(tat_id)
            self.state.tat_texts[i].append(tat_prompts[tat_id])
            self.state.orche_advice_texts[i].append(advice_texts[i])
        
        # Adapt — inject redundancy correction if above threshold
        redundancy_scores = getattr(self, '_redundancy_scores', [0.0] * self.cfg.num_thinkers)
        adapted_inner_voices = extract_adapted_inner_voices(reply_text, self.cfg.num_thinkers)
        for idx, adapted_inner_voice in enumerate(adapted_inner_voices):
            if idx < len(redundancy_scores) and redundancy_scores[idx] >= self.cfg.redundancy_similarity_threshold:
                correction = ("Wait, looking at the recent workspace, my thoughts are too similar to "
                              "what others have already said. I need to pivot, challenge the current "
                              "consensus, and explore a completely different angle. ")
                adapted_inner_voice = correction + adapted_inner_voice
            self.state.adapted_inner[idx].append(adapted_inner_voice)

        # Log to chat
        self.chat.add_message_from_string(
            role="user",
            content=content,
            timestep=k,
            recipient=recipient
        )
        self.chat.add_message_from_string(
            role=recipient,
            content=reply_text,
            timestep=k,
            recipient="all"
        )


    # ------------------------------------------------------------------
    # 🚀 Public API -----------------------------------------------------
    # ------------------------------------------------------------------

    async def run(self, question: str, *, ref_answer: str = "", golden_answer: str = "", chat_path: str = None, summary_path: str = None, dataset_name: str = None) -> Dict[str, Any]:
        self.log.info("▶️  Few‑Words Orchestrator started (%d thinkers, %d rounds)",
                      self.cfg.num_thinkers, self.cfg.num_rounds)
        if self.cfg.use_open_ended_mode:
            ref_answer = ""
            golden_answer = ""
        for k in range(1, self.cfg.num_rounds + 1):
            self.log.info(f"— Round {k} —")
            if k == 1:
                if self.cfg.use_orche_csa_mode:
                    self.log.info(f"Round {0}: Initial Selection-Adaptation Step")
                    await self._step_orchestrator_chop_select_adapt(question, ref_answer, golden_answer, 0)
                # elif self.cfg.use_orchestrator_initial_select:
                else:
                    self.log.info(f"Round {0}: Initial Select Step")
                    await self._step_orchestrator_tat(question, ref_answer, golden_answer, 0)
                    if self.cfg.use_thinker_adapt_gen_mode:
                        self.log.info(f"Round {0}: Initial Adapt Step")
                        await self._step_thinker_adapt(question, 0)                    
                    else:
                        self.log.info(f"Round {0}: Initial Adapt and Impl Step")
                        await self._step_thinker_adapt(question, 0)
                        await self._step_thinker_impl(question, 0)


                self.log.info(f"Round {0}: Initial Gen Step")
                await self._step_thinker_initial(question, 0)

                if self.cfg.use_thinker_ans_gen_mode:
                    await self._step_thinker_ans_gen(question, 0)
                    await self._step_orchestrator_turn_ans_eval(question, ref_answer, golden_answer, 0)

            if self.cfg.use_orche_csa_mode:
                self.log.info(f"Round {k}: Rejection-Selection-Adaptation step")
                await self._step_orchestrator_chop_select_adapt(question, ref_answer, golden_answer, k)
                # V2: chunk edited traces into micro-rounds for workspace
                self.log.info(f"Round {k}: Micro-round chunking step")
                await self._step_micro_rounds(k)
            else:
                self.log.info(f"Round {k}: Rejection step")
                await self._step_tag()
                chop = await self._step_orchestrator_chop(question, ref_answer, golden_answer, k)
                await self._step_edit(chop)
                # V2: chunk edited traces into micro-rounds for workspace
                self.log.info(f"Round {k}: Micro-round chunking step")
                await self._step_micro_rounds(k)

                self.log.info(f"Round {k}: Selection step")
                await self._step_orchestrator_tat(question, ref_answer, golden_answer, k)

                if self.cfg.use_thinker_adapt_gen_mode:
                    self.log.info(f"Round {k}: Adapt step")
                    await self._step_thinker_adapt(question, k)
                else:
                    self.log.info(f"Round {k}: Adapt and Impl step")
                    await self._step_thinker_adapt(question, k)
                    await self._step_thinker_impl(question, k)

            # await self._reduce_context()  # TODO: Deprecated. keep all messages
            
            self.log.info(f"Round {k}: Gen step")
            await self._step_thinker_gen(question, k)

            if self.cfg.use_thinker_ans_gen_mode:   # NOTE: to be depricated. obsolete now.
                self.log.info(f"Round {k}: Ans gen and Eval step")
                await self._step_thinker_ans_gen(question, k)
                await self._step_orchestrator_turn_ans_eval(question, ref_answer, golden_answer, k)

            if self.cfg.use_orche_judge and k > 2 and k % self.cfg.orche_judge_every_k_rounds == 0:
                self.log.info(f"Round {k}: Judge eval step")
                await self._step_orche_judge_gt(question, ref_answer, golden_answer, k)
                
            await self._step_evaluate_trace(question, ref_answer, golden_answer, k)
            
            self.log.debug(f"==== Round {k} state ==== \n{self.state}\n")
            
            # Write chat log and summary after each round if paths are provided
            if chat_path:
                self.chat.write_to_jsonl(chat_path)
            
            if summary_path:
                summary = await self._create_summary(dataset_name, question, ref_answer, golden_answer)
                with open(summary_path, 'w') as f:
                    json.dump(summary, f, indent=2, ensure_ascii=True)

        self.log.info("✅  Finished all rounds")
        return await self._create_summary()
    
    async def _create_summary(self, 
                              dataset_name: str = None,
                              question: str = None, 
                              ref_answer: str = None, golden_answer: str = None):
        return {
            "dataset_name": dataset_name,
            "question": question,
            "ref_answer": ref_answer,
            "golden_answer": golden_answer,
            "group_traces": self.state.group_traces,
            "chop_points": self.state.chop_points,
            "tat_ids": self.state.tat_ids,
            "tat_texts": self.state.tat_texts,
            "orche_advice_texts": self.state.orche_advice_texts,
            "adapted_inner": self.state.adapted_inner,
            "implemented_inner": self.state.implemented_inner,
            "judge_traces": self.state.judge_traces,
            "group_ans_traces": self.state.group_ans_traces,
            "orche_turn_ans_eval": self.state.orche_turn_eval_traces,
            "evaluations": self.state.evaluations,
            "costs": self.state.stage_costs,
            "round_traces": dict(self.state.round_traces),
            "micro_rounds": dict(self.state.micro_rounds),
        }


# ---------------------------------------------------------------------------
# 🔧 Minimal stub models for quick testing ----------------------------------
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./default_config.yaml")
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    cfg = FewWordsOrcheConfig(**config_dict['few_words'])


    # Create thinker model
    thinker_model = ModelFactory.create_model(
        config_dict["thinker"]["model_name"],
        config_dict["thinker"]["model_config"]
    )
    
    # Create orchestrator model
    orchestrator_model = ModelFactory.create_model(
        config_dict["orchestrator"]["model_name"],
        config_dict["orchestrator"]["model_config"]
    )

    orchestrator = FewWordsOrchestrator(cfg, thinker_model, orchestrator_model)
    # Use a temp file for chat logging

    chat_path = f"{str(Path(__file__).parent)}/test_m1k.jsonl"
    result = asyncio.run(orchestrator.run(
        question=config_dict['question'],
        ref_answer=config_dict['reference_answer'],
        golden_answer=config_dict['golden_answer'],
        chat_path=chat_path
    ))
    print("\n=== Test Results ===")
    print("Final continuations:", result["group_traces"])
    print("Chop points:", result["chop_points"])
    print("TAT ids:", result["tat_ids"])
    print("Chat log written to:", chat_path)
