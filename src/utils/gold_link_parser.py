"""Parse gold Wikidata QIDs and PIDs from LC-QuAD sparql_wikidata strings."""

from __future__ import annotations

import re
from typing import Iterable

# Entities: wd:Q42, <http://www.wikidata.org/entity/Q42>
ENTITY_RE = re.compile(
    r"(?:wd:|wikidata\.org/entity/)(Q\d+)",
    re.IGNORECASE,
)

# Properties in any common prefix: wdt:P31, p:P31, ps:P31, pq:P31, pr:P31, wdtn:P31
PROPERTY_RE = re.compile(
    r"(?:wdtn?:|p[snqrxvt]?:|wikidata\.org/(?:prop|direct)/)(P\d+)",
    re.IGNORECASE,
)


def parse_entities(sparql: str) -> list[str]:
    """Return unique QIDs in order of first appearance."""
    if not sparql:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for match in ENTITY_RE.finditer(sparql):
        qid = match.group(1).upper()
        if qid not in seen:
            seen.add(qid)
            out.append(qid)
    return out


def parse_properties(sparql: str) -> list[str]:
    """Return unique PIDs in order of first appearance."""
    if not sparql:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for match in PROPERTY_RE.finditer(sparql):
        pid = match.group(1).upper()
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def parse_gold_links(sparql: str) -> dict[str, list[str]]:
    """Return {'entities': [...], 'properties': [...]} from a SPARQL string."""
    return {
        "entities": parse_entities(sparql),
        "properties": parse_properties(sparql),
    }


def annotate_sample(sample: dict) -> dict:
    """
    Return a shallow copy of *sample* with gold_entities / gold_properties added.
    Prefers sparql_wikidata; falls back to 'sparql' or 'SQL' keys for flexibility.
    """
    out = dict(sample)
    sparql = (
        sample.get("sparql_wikidata")
        or sample.get("sparql")
        or sample.get("SQL")
        or ""
    )
    links = parse_gold_links(sparql)
    out["gold_entities"] = links["entities"]
    out["gold_properties"] = links["properties"]
    out["sparql"] = sparql.strip()
    return out


def annotate_dataset(samples: Iterable[dict]) -> list[dict]:
    return [annotate_sample(s) for s in samples]
