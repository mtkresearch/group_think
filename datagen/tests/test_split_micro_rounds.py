"""T-1.1 Tests for split_into_micro_rounds helper."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fwo_algo import split_into_micro_rounds


# T-1.1.1 Basic sentence splitting
def test_basic_sentence_splitting_1():
    micro, tail = split_into_micro_rounds("Hello world. How are you? I am fine.", 1)
    assert micro == ["Hello world.", "How are you?", "I am fine."]
    assert tail == ""


def test_basic_sentence_splitting_2():
    micro, tail = split_into_micro_rounds("Hello world. How are you? I am fine.", 2)
    assert micro == ["Hello world. How are you?", "I am fine."]
    assert tail == ""


# T-1.1.2 Multi-language sentence enders
def test_multi_language_enders():
    enders = ['。', '۔', '؟', '।', '…', '‽', '！', '？']
    for ch in enders:
        text = f"Sentence one{ch} Sentence two{ch}"
        micro, tail = split_into_micro_rounds(text, 1)
        assert len(micro) == 2, f"Failed for ender '{ch}': got {micro}"
        assert tail == ""


# T-1.1.3 Code block preservation
def test_code_block_preservation():
    text = "Start. ```python\nprint('hello.')\n``` End."
    micro, tail = split_into_micro_rounds(text, 1)
    # The dot inside the code block should NOT cause a split
    # "Start." is one sentence, "```...``` End." is another
    assert any("print('hello.')" in m for m in micro), f"Code block content lost: {micro}"
    assert tail == "" or all("```" not in t for t in [tail])


# T-1.1.4 Nested / consecutive code blocks
def test_consecutive_code_blocks():
    text = "Before. ```code1.``` Middle sentence. ```code2.``` After."
    micro, tail = split_into_micro_rounds(text, 1)
    full = " ".join(micro) + " " + tail
    assert "code1." in full
    assert "code2." in full
    assert "Middle sentence." in " ".join(micro)


# T-1.1.5 Incomplete trailing text returned as tail
def test_incomplete_trailing_text():
    text = "Complete sentence. Incomplete trailing text without ending"
    micro, tail = split_into_micro_rounds(text, 1)
    assert micro == ["Complete sentence."]
    assert tail == "Incomplete trailing text without ending"


# T-1.1.6 Empty input
def test_empty_input():
    micro, tail = split_into_micro_rounds("", 1)
    assert micro == []
    assert tail == ""


# T-1.1.7 No sentence-ending characters
def test_no_sentence_enders():
    text = "This has no ending punctuation"
    micro, tail = split_into_micro_rounds(text, 1)
    assert micro == []
    assert tail == "This has no ending punctuation"


# T-1.1.8 sentences_per_micro_turn larger than sentence count
def test_large_sentences_per_micro_turn():
    micro, tail = split_into_micro_rounds("One. Two.", 5)
    assert micro == ["One. Two."]
    assert tail == ""
