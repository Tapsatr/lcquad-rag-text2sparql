"""
Sentinel tokenisation for Wikidata SPARQL, following Banerjee et al. SIGIR 2022.

T5's AutoTokenizer shreds URI prefixes; mapping prefixes + SPARQL keywords to
``<extra_id_N>`` (native T5 sentinel tokens) keeps them atomic through generate().

Reference: https://github.com/debayan/sigir2022-sparqlbaselines
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# Ordered SPARQL / Wikidata vocabulary mapped to <extra_id_0>, <extra_id_1>, ...
# Keep stable — changing order invalidates trained checkpoints.
DEFAULT_VOCAB: list[str] = [
    '"',
    "(",
    "rdfs:label",
    "by",
    "ask",
    ">",
    "select",
    "limit",
    "?sbj",
    ")",
    "lang",
    "year",
    "}",
    "?value",
    "desc",
    "where",
    "distinct",
    "filter",
    "lcase",
    "order",
    "<",
    "asc",
    "en",
    "contains",
    "as",
    ",",
    "strstarts",
    "{",
    "'",
    "count",
    "=",
    ".",
    "?vr0",
    "?vr1",
    "?vr2",
    "?vr3",
    "?vr4",
    "?vr5",
    "?vr6",
    "?vr0_label",
    "?vr1_label",
    "?vr2_label",
    "?vr3_label",
    "?vr4_label",
    "?vr5_label",
    "?vr6_label",
    "wd:",
    "wdt:",
    "ps:",
    "p:",
    "pq:",
    "pr:",
    "wdtn:",
    "pqv:",
    "psv:",
    "?maskvar1",
    "[DEF]",
    "null",
    "union",
    "optional",
    "group",
    "having",
    "bind",
    "values",
    "minus",
    "not",
    "exists",
    "bound",
    "xsd:integer",
    "xsd:double",
    "xsd:float",
    "xsd:dateTime",
    "true",
    "false",
]

# Prefixes that must stay atomic (longest first for replace).
PREFIXES: list[str] = [
    "wdtn:",
    "pqv:",
    "psv:",
    "wdt:",
    "wd:",
    "ps:",
    "pq:",
    "pr:",
    "p:",
]

VAR_RE = re.compile(r"\?[A-Za-z_][A-Za-z0-9_]*")
QID_TOKEN_RE = re.compile(r"^q\d+$", re.IGNORECASE)
PID_TOKEN_RE = re.compile(r"^p\d+$", re.IGNORECASE)
DECIMAL_SPACE_RE = re.compile(r"(\d) \. (\d)")


@dataclass(frozen=True)
class SentinelVocab:
    """Bidirectional map between surface tokens and T5 sentinel IDs."""

    token_to_sentinel: dict[str, str]
    sentinel_to_token: dict[str, str]

    @classmethod
    def from_vocab(cls, vocab: list[str] | None = None) -> "SentinelVocab":
        vocab = list(vocab or DEFAULT_VOCAB)
        token_to_sentinel = {tok: f"<extra_id_{i}>" for i, tok in enumerate(vocab)}
        sentinel_to_token = {v: k for k, v in token_to_sentinel.items()}
        return cls(token_to_sentinel, sentinel_to_token)

    def encode_token(self, token: str) -> str:
        return self.token_to_sentinel.get(token, token)

    def decode_sentinel(self, token: str) -> str:
        return self.sentinel_to_token.get(token, token)


def _space_sparql(sparql: str) -> str:
    """Insert spaces around structural tokens (Banerjee-style)."""
    s = sparql
    for a, b in (
        ("(", " ( "),
        (")", " ) "),
        ("{", " { "),
        ("}", " } "),
        (",", " , "),
        ("=", " = "),
        (".", " . "),
    ):
        s = s.replace(a, b)
    # Prefixes: "wd:Q42" -> "wd: Q42"
    for pref in PREFIXES:
        s = re.sub(rf"(?<!\w){re.escape(pref)}", f"{pref} ", s)
    # Quotes around literals
    s = s.replace("'", " ' ")
    s = s.replace('"', ' " ')
    return re.sub(r"\s+", " ", s).strip()


def _protect_literals(sparql: str) -> tuple[str, dict[str, str]]:
    """Replace quoted literals with placeholders so spacing does not break them."""
    mapping: dict[str, str] = {}

    def _sub(match: re.Match) -> str:
        key = f"###LIT{len(mapping)}###"
        mapping[key] = match.group(1)
        return f"' {key} '"

    # Single-quoted literals (LC-QuAD style)
    out = re.sub(r"'([^']*)'", _sub, sparql)
    return out, mapping


def _restore_literals(text: str, mapping: dict[str, str]) -> str:
    for key, val in mapping.items():
        text = text.replace(key, val)
    return text


def canonicalize_variables(sparql: str) -> str:
    """Rename SPARQL variables to ?vr0, ?vr1, ... (sorted by first appearance)."""
    seen: list[str] = []
    for match in VAR_RE.finditer(sparql):
        var = match.group(0)
        if var == "?maskvar1":
            continue
        if var not in seen:
            seen.append(var)
    out = sparql
    for idx, var in enumerate(seen):
        if idx > 6:
            # Extra vars keep original names; vocab only covers ?vr0..?vr6
            break
        out = re.sub(rf"{re.escape(var)}\b", f"?vr{idx}", out)
    return out


def encode_sparql_target(sparql: str, vocab: SentinelVocab | None = None) -> str:
    """Encode gold SPARQL into sentinel form used as the T5 target."""
    vocab = vocab or SentinelVocab.from_vocab()
    protected, lit_map = _protect_literals(sparql)
    spaced = _space_sparql(protected).lower()
    spaced = canonicalize_variables(spaced)

    tokens = spaced.split()
    encoded = [vocab.encode_token(tok) for tok in tokens]
    text = " ".join(encoded)
    return _restore_literals(text, lit_map)


def build_input_text(
    question: str,
    entities: list[tuple[str, str]],
    relations: list[tuple[str, str]],
    vocab: SentinelVocab | None = None,
    shuffle: bool = True,
    seed: int | None = None,
) -> str:
    """
    Build Banerjee-style T5 input.

    entities / relations: list of (id, label) e.g. ("Q76", "Barack Obama").
    Each linked item is appended as: [DEF] <prefix> <id> <label>
    """
    import random

    vocab = vocab or SentinelVocab.from_vocab()
    q = (question or "").replace("{", "").replace("}", "").strip()
    def_tok = vocab.encode_token("[DEF]")
    wd = vocab.encode_token("wd:")
    # Relations may appear under different prefixes in gold SPARQL; for input
    # we always present them as wdt: + PID + label (model learns to pick prefix).
    wdt = vocab.encode_token("wdt:")

    chunks: list[str] = []
    for qid, label in entities:
        qid_l = qid.lower() if qid else ""
        lab = (label or "null").strip().lower() or "null"
        chunks.append(f"{def_tok} {wd} {qid_l} {lab}")
    for pid, label in relations:
        pid_l = pid.lower() if pid else ""
        lab = (label or "null").strip().lower() or "null"
        chunks.append(f"{def_tok} {wdt} {pid_l} {lab}")

    if shuffle and chunks:
        rng = random.Random(seed)
        rng.shuffle(chunks)

    if chunks:
        return (q + " " + " ".join(chunks)).strip()
    return q


def decode_sentinels(text: str, vocab: SentinelVocab | None = None) -> str:
    """Replace ``<extra_id_N>`` with surface tokens; capitalize Q/P ids."""
    vocab = vocab or SentinelVocab.from_vocab()
    # T5 sometimes emits space-separated sentinels like < extra_id_0 >
    text = re.sub(r"<\s*extra_id_(\d+)\s*>", r"<extra_id_\1>", text)
    # Drop pad / eos artefacts
    for junk in ("<pad>", "</s>", "<s>"):
        text = text.replace(junk, " ")

    parts = text.split()
    out: list[str] = []
    for tok in parts:
        surface = vocab.decode_sentinel(tok)
        if QID_TOKEN_RE.match(surface):
            surface = "Q" + surface[1:]
        elif PID_TOKEN_RE.match(surface):
            surface = "P" + surface[1:]
        out.append(surface)
    return " ".join(out)


def detokenize_sparql(spaced: str) -> str:
    """Glue spaced SPARQL tokens into an executable query string."""
    s = spaced.strip()
    s = s.replace(" ( ", "(").replace(" )", ")")
    s = s.replace("( ", "(").replace(" )", ")")
    s = s.replace(" }", "}").replace("} ", "} ")
    for pref in PREFIXES:
        s = s.replace(f"{pref} ", pref)
    s = s.replace(" , ", ", ")
    s = s.replace(" = ", "=")
    s = re.sub(r"'\s+", "'", s)
    s = re.sub(r"\s+'", "'", s)
    s = re.sub(r'"\s+', '"', s)
    s = re.sub(r'\s+"', '"', s)
    # Decimal restoration: "22 . 4" -> "22.4"
    s = DECIMAL_SPACE_RE.sub(r"\1.\2", s)
    return re.sub(r"\s+", " ", s).strip()


def decode_to_sparql(model_output: str, vocab: SentinelVocab | None = None) -> str:
    """Full decode: sentinels → tokens → glued SPARQL."""
    return detokenize_sparql(decode_sentinels(model_output, vocab))
