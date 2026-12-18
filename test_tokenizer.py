from tokenizer import CharTokenizer
from pathlib import Path
import pytest

input_file_path = Path(__file__).parent / "data" / "input.txt"


def test_known_mapping():
    # build mapping with a tiny corpus
    tok = CharTokenizer("hello")
    assert tok.encode("hello") == [1, 0, 2, 2, 3]


def test_round_trip_small():
    # decoding the encoded text should give the same output as input
    tok = CharTokenizer("hello")
    assert tok.decode(tok.encode("hello")) == "hello"


def test_unseen_char_raises():
    # a KeyError is raised when the character isn't in the corpus
    tok = CharTokenizer("hello")
    with pytest.raises(KeyError):
        tok.encode("z")


@pytest.mark.skipif(not input_file_path.exists(), reason="data/input.txt missing")
def test_full_corpus():
    text = input_file_path.read_text(encoding="UTF-8")
    tok = CharTokenizer(text)
    assert len(tok.stoi) == 65
    assert tok.decode(tok.encode(text)) == text
