"""T-1.2 Tests for _build_interleaved_workspace method."""
import sys
from pathlib import Path
from collections import defaultdict
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fwo_algo import FewWordsOrcheConfig, RoundState, FewWordsOrchestrator


def _make_orchestrator(num_thinkers=2, num_rounds=4, recent_workspace_rounds=1,
                       keep_incomplete_tail=False):
    cfg = FewWordsOrcheConfig(
        thinker_system_prompt="test",
        orchestrator_system_prompt="test",
        num_thinkers=num_thinkers,
        num_rounds=num_rounds,
        recent_workspace_rounds=recent_workspace_rounds,
        keep_incomplete_tail=keep_incomplete_tail,
    )
    mock_model = MagicMock()
    orch = FewWordsOrchestrator.__new__(FewWordsOrchestrator)
    orch.cfg = cfg
    orch.state = RoundState()
    return orch


# T-1.2.1 Round 0 — no past/recent workspace
def test_round0_only_current():
    orch = _make_orchestrator(num_thinkers=2)
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=0)
    assert "---current thinker workspace---" in ws
    assert "---thinker past workspace---" not in ws
    assert "---thinker recent workspace---" not in ws


# T-1.2.2 Round 1 — recent workspace only
def test_round1_recent_only():
    orch = _make_orchestrator(num_thinkers=2, recent_workspace_rounds=1)
    orch.state.micro_rounds[0] = {
        0: ["T0 micro 0", "T0 micro 1"],
        1: ["T1 micro 0", "T1 micro 1"],
    }
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=1)
    assert "---thinker recent workspace---" in ws
    assert "---thinker past workspace---" not in ws
    assert "thinker 1[0.0]: T0 micro 0" in ws
    assert "thinker 2[0.0]: T1 micro 0" in ws
    assert "thinker 1[0.1]: T0 micro 1" in ws
    assert "thinker 2[0.1]: T1 micro 1" in ws


# T-1.2.3 Round 3 — past + recent split
def test_round3_past_and_recent():
    orch = _make_orchestrator(num_thinkers=2, recent_workspace_rounds=1)
    for r in range(3):
        orch.state.micro_rounds[r] = {
            0: [f"T0-R{r}"],
            1: [f"T1-R{r}"],
        }
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=3)
    assert "---thinker past workspace---" in ws
    assert "---thinker recent workspace---" in ws
    # Past should have rounds 0, 1
    assert "thinker 1[0.0]: T0-R0" in ws
    assert "thinker 1[1.0]: T0-R1" in ws
    # Recent should have round 2
    assert "thinker 1[2.0]: T0-R2" in ws


# T-1.2.4 Round-robin interleaving order
def test_round_robin_order():
    orch = _make_orchestrator(num_thinkers=3, recent_workspace_rounds=1)
    orch.state.micro_rounds[0] = {
        0: ["a", "b"],
        1: ["c", "d", "e"],
        2: ["f"],
    }
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=1)
    # Extract only the recent workspace section (before current workspace)
    recent_section = ws.split("---current thinker workspace---")[0]
    lines = [l for l in recent_section.split("\n") if l.startswith("thinker ")]
    # Recent workspace only (round 0)
    expected = [
        "thinker 1[0.0]: a",
        "thinker 2[0.0]: c",
        "thinker 3[0.0]: f",
        "thinker 1[0.1]: b",
        "thinker 2[0.1]: d",
        "thinker 2[0.2]: e",
    ]
    assert lines == expected, f"Got: {lines}"


# T-1.2.5 Final round inner voice override
def test_final_round_inner_voice():
    orch = _make_orchestrator(num_thinkers=2, num_rounds=4)
    orch.state.adapted_inner[0] = ["some adapted voice"]
    # cur_round == num_rounds triggers final round
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=4)
    assert "I must complete my final thought now and provide my final answer." in ws


# T-1.2.6 adapted_inner fallback
def test_adapted_inner_fallback():
    orch = _make_orchestrator(num_thinkers=2, num_rounds=4)
    # No adapted_inner entries
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=1)
    assert "I will continue my thinking process." in ws

    # With adapted_inner, uses last element
    orch.state.adapted_inner[0] = ["first", "second"]
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=1)
    assert "second" in ws


# T-1.2.7 Continuation seed from previous round tail
def test_continuation_seed():
    orch = _make_orchestrator(num_thinkers=2, keep_incomplete_tail=True)
    orch.state.tails[0] = {0: "partial thought"}
    ws = orch._build_interleaved_workspace(cur_idx=0, cur_round=1)
    assert "partial thought" in ws

    # keep_incomplete_tail=False -> no seed
    orch2 = _make_orchestrator(num_thinkers=2, keep_incomplete_tail=False)
    orch2.state.tails[0] = {0: "partial thought"}
    ws2 = orch2._build_interleaved_workspace(cur_idx=0, cur_round=1)
    assert "partial thought" not in ws2
