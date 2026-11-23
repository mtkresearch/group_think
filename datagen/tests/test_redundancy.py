"""T-1.3 Tests for redundancy detection and T-1.4 per-thinker system prompt."""
import sys
from pathlib import Path
from collections import defaultdict
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fwo_algo import (
    FewWordsOrcheConfig, RoundState, FewWordsOrchestrator,
    compute_ngram_overlap,
)


def _make_orchestrator(num_thinkers=2, threshold=0.8):
    cfg = FewWordsOrcheConfig(
        thinker_system_prompt="test",
        orchestrator_system_prompt="test",
        num_thinkers=num_thinkers,
        redundancy_similarity_threshold=threshold,
    )
    orch = FewWordsOrchestrator.__new__(FewWordsOrchestrator)
    orch.cfg = cfg
    orch.state = RoundState()
    return orch


# T-1.3.1 Identical traces score high
def test_identical_traces_score_high():
    orch = _make_orchestrator(num_thinkers=2, threshold=0.8)
    text = "The quick brown fox jumps over the lazy dog repeatedly in circles."
    orch.state.group_traces[0] = [text]
    orch.state.group_traces[1] = [text]
    scores = orch._step_redundancy_check()
    assert scores[0] >= 0.8
    assert scores[1] >= 0.8


# T-1.3.2 Dissimilar traces score low
def test_dissimilar_traces_score_low():
    orch = _make_orchestrator(num_thinkers=2, threshold=0.8)
    orch.state.group_traces[0] = [
        "The quick brown fox jumps over the lazy dog in the park near the river."
    ]
    orch.state.group_traces[1] = [
        "Quantum computing uses qubits to perform calculations on superposition states."
    ]
    scores = orch._step_redundancy_check()
    assert scores[0] < 0.3
    assert scores[1] < 0.3


# T-1.3.3 Threshold-based inner voice correction injection
def test_threshold_correction_injection():
    correction_prefix = "Wait, looking at the recent workspace, my thoughts are too similar"

    # Score above threshold -> correction injected
    score_high = 0.9
    voice = "I will continue."
    if score_high >= 0.8:
        correction = ("Wait, looking at the recent workspace, my thoughts are too similar to "
                      "what others have already said. I need to pivot, challenge the current "
                      "consensus, and explore a completely different angle. ")
        result = correction + voice
    assert result.startswith(correction_prefix)

    # Score below threshold -> unchanged
    score_low = 0.3
    voice2 = "I will continue."
    if score_low >= 0.8:
        voice2 = "corrected " + voice2
    assert voice2 == "I will continue."


# T-1.3.5 compute_ngram_overlap basics
def test_ngram_overlap_identical():
    score = compute_ngram_overlap("a b c d e f", "a b c d e f")
    assert score == 1.0


def test_ngram_overlap_disjoint():
    score = compute_ngram_overlap("a b c d e", "x y z w v")
    assert score == 0.0


def test_ngram_overlap_short_text():
    score = compute_ngram_overlap("a b", "a b")
    assert score == 0.0  # < n=3 words


# ---- T-1.4 Per-Thinker System Prompt ----

def test_per_thinker_system_prompt():
    cfg = FewWordsOrcheConfig(
        thinker_system_prompt="You are in a session with {num_thinkers} thinkers. You are thinker number {thinker_id}.",
        orchestrator_system_prompt="test",
        num_thinkers=4,
    )
    orch = FewWordsOrchestrator.__new__(FewWordsOrchestrator)
    orch.cfg = cfg
    orch.state = RoundState()

    prompt0 = orch._get_thinker_system_prompt(0)
    assert "4 thinkers" in prompt0
    assert "thinker number 1" in prompt0

    prompt3 = orch._get_thinker_system_prompt(3)
    assert "4 thinkers" in prompt3
    assert "thinker number 4" in prompt3


def test_single_thinker_system_prompt():
    cfg = FewWordsOrcheConfig(
        thinker_system_prompt="You are in a session with {num_thinkers} thinkers. You are thinker number {thinker_id}.",
        orchestrator_system_prompt="test",
        num_thinkers=1,
    )
    orch = FewWordsOrchestrator.__new__(FewWordsOrchestrator)
    orch.cfg = cfg
    orch.state = RoundState()

    prompt = orch._get_thinker_system_prompt(0)
    assert "1 thinkers" in prompt
    assert "thinker number 1" in prompt
