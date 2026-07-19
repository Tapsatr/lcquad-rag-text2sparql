#!/usr/bin/env python3
"""Offline self-check for gold_link_parser (no network)."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.utils.gold_link_parser import parse_gold_links, annotate_sample

SAMPLE = (
    " select distinct ?obj where { wd:Q188920 wdt:P2813 ?obj . "
    "?obj wdt:P31 wd:Q1002697 } "
)

links = parse_gold_links(SAMPLE)
assert links["entities"] == ["Q188920", "Q1002697"], links
assert links["properties"] == ["P2813", "P31"], links

annotated = annotate_sample({"question": "test", "sparql_wikidata": SAMPLE, "uid": 1})
assert annotated["gold_entities"] == ["Q188920", "Q1002697"]
assert annotated["gold_properties"] == ["P2813", "P31"]
assert "wd:Q188920" in annotated["sparql"]

print("gold_link_parser self-check PASSED")
print(f"  entities={links['entities']}")
print(f"  properties={links['properties']}")
