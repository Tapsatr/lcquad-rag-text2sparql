#!/usr/bin/env python3
"""Smoke-test the SPARQL executor against QLever or WDQS."""

from __future__ import annotations

import argparse
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import config
from src.utils.wikidata_executor import WikidataExecutor, answers_equal, normalize_results

# Simple known query: instance of (P31) of Douglas Adams (Q42) includes human (Q5)
SMOKE_QUERY = """
SELECT ?item WHERE {
  wd:Q42 wdt:P31 ?item .
}
LIMIT 20
"""


def main():
    parser = argparse.ArgumentParser(description="Smoke-test Wikidata SPARQL executor.")
    parser.add_argument("--executor", choices=["qlever", "wdqs"], default=None)
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args()

    backend = args.executor or config.SPARQL_EXECUTOR
    executor = WikidataExecutor(backend=backend, endpoint=args.endpoint)
    print(f"Backend: {executor.backend}")
    print(f"Endpoint: {executor.endpoint}")
    print("Running smoke query (Q42 P31)...")

    status, results = executor.execute(SMOKE_QUERY)
    print(f"Status: {status}")
    if status != "success":
        print("FAILED. Is the endpoint up? For WDQS try: SPARQL_EXECUTOR=wdqs")
        sys.exit(1)

    norm = normalize_results(results)
    print(f"Normalized answers ({len(norm) if hasattr(norm, '__len__') else type(norm)}): {norm}")

    # Self-consistency: execute twice and compare
    status2, results2 = executor.execute(SMOKE_QUERY)
    if status2 == "success" and answers_equal(results, results2):
        print("Self-consistency OK (answers_equal).")
    else:
        print("WARNING: self-consistency check failed.")

    # Gold-vs-pred simulation: same query twice should match
    print("Smoke test PASSED.")


if __name__ == "__main__":
    main()
