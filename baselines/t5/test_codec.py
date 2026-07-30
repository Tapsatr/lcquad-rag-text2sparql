"""Round-trip tests for sentinel codec (no GPU / HF required)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.t5.sentinel_codec import (
    SentinelVocab,
    build_input_text,
    decode_to_sparql,
    encode_sparql_target,
)


def test_prefix_survives_roundtrip():
    vocab = SentinelVocab.from_vocab()
    sparql = "SELECT ?vr0 WHERE { wd:Q42 wdt:P31 ?vr0 }"
    encoded = encode_sparql_target(sparql, vocab)
    assert "<extra_id_" in encoded
    assert "wd:" not in encoded or encoded.count("wd:") == 0
    decoded = decode_to_sparql(encoded, vocab)
    assert "wd:Q42" in decoded.replace(" ", "")
    assert "wdt:P31" in decoded.replace(" ", "")
    assert "SELECT" in decoded.upper() or "select" in decoded


def test_literal_copy():
    vocab = SentinelVocab.from_vocab()
    sparql = "ASK WHERE { wd:Q2084454 wdt:P5066 ?obj filter(?obj = 22.4) }"
    encoded = encode_sparql_target(sparql, vocab)
    # Unquoted decimals are split around '.' then rematerialized on decode
    assert "22" in encoded and "4" in encoded
    decoded = decode_to_sparql(encoded, vocab)
    assert "22.4" in decoded.replace(" ", "") or "22.4" in decoded


def test_input_contains_def_and_ids():
    vocab = SentinelVocab.from_vocab()
    text = build_input_text(
        "Who is Barack Obama?",
        entities=[("Q76", "Barack Obama")],
        relations=[("P31", "instance of")],
        vocab=vocab,
        shuffle=False,
    )
    assert "Who is Barack Obama?" in text
    assert "q76" in text
    assert "p31" in text
    assert vocab.encode_token("[DEF]") in text


def test_ask_select_keywords_are_sentinels():
    vocab = SentinelVocab.from_vocab()
    assert vocab.encode_token("select").startswith("<extra_id_")
    assert vocab.encode_token("ask").startswith("<extra_id_")
    assert vocab.encode_token("wd:").startswith("<extra_id_")


if __name__ == "__main__":
    test_prefix_survives_roundtrip()
    test_literal_copy()
    test_input_contains_def_and_ids()
    test_ask_select_keywords_are_sentinels()
    print("All sentinel_codec tests passed.")
