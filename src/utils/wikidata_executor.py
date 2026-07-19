"""
Pluggable SPARQL executor for LC-QuAD evaluation.

Primary: self-hosted QLever (config.SPARQL_EXECUTOR = "qlever")
Fallback / smoke: live WDQS (config.SPARQL_EXECUTOR = "wdqs")

Drift neutralization: execute gold SPARQL on the *same* endpoint as predictions
and compare answer sets (set-equality of normalized bindings).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import config

# Prefixes commonly omitted in LC-QuAD gold SPARQL
DEFAULT_PREFIXES = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wdtn: <http://www.wikidata.org/prop/direct-normalized/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX pr: <http://www.wikidata.org/prop/reference/>
PREFIX pqv: <http://www.wikidata.org/prop/qualifier/value/>
PREFIX psv: <http://www.wikidata.org/prop/statement/value/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX bd: <http://www.bigdata.com/rdf#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX schema: <http://schema.org/>
"""


def ensure_prefixes(sparql: str) -> str:
    """Prepend standard Wikidata prefixes if the query has none."""
    if not sparql:
        return sparql
    if re.search(r"^\s*PREFIX\s+", sparql, re.IGNORECASE | re.MULTILINE):
        return sparql
    return DEFAULT_PREFIXES + "\n" + sparql


def _normalize_value(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        # Strip common Wikidata URI prefixes for stable comparison
        for prefix in (
            "http://www.wikidata.org/entity/",
            "http://www.wikidata.org/prop/direct/",
            "http://www.wikidata.org/prop/",
            "wd:",
            "wdt:",
        ):
            if s.startswith(prefix):
                s = s[len(prefix):]
                break
        # Try numeric
        try:
            if "." in s:
                return round(float(s), 4)
            return int(s)
        except ValueError:
            return s.lower()
    return val


def _binding_to_tuple(binding: dict) -> tuple:
    """Convert one SPARQL JSON binding row to a comparable tuple."""
    items = []
    for var in sorted(binding.keys()):
        cell = binding[var]
        if isinstance(cell, dict):
            items.append(_normalize_value(cell.get("value", "")))
        else:
            items.append(_normalize_value(cell))
    return tuple(items)


def normalize_results(raw: dict | bool | list | None) -> frozenset | bool | frozenset:
    """
    Normalize executor results for set-equality comparison.

    - ASK -> bool
    - SELECT -> frozenset of binding tuples
    """
    if raw is None:
        return frozenset()
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, list):
        # Already list of tuples / rows
        return frozenset(tuple(_normalize_value(v) for v in row) if not isinstance(row, tuple)
                         else tuple(_normalize_value(v) for v in row)
                         for row in raw)
    if isinstance(raw, dict):
        if "boolean" in raw:
            return bool(raw["boolean"])
        bindings = raw.get("results", {}).get("bindings", [])
        return frozenset(_binding_to_tuple(b) for b in bindings)
    return frozenset()


def answers_equal(pred, gold) -> bool:
    """Compare normalized answer sets (bindings, boolean, or scalar)."""
    np = normalize_results(pred)
    ng = normalize_results(gold)
    return np == ng


def is_empty_result(raw) -> bool:
    """True only for an empty SELECT binding set.

    ASK results (booleans) are never "empty" — False is a valid answer.
    COUNT / aggregate SELECTs always return a row, so they are non-empty too.
    Used to exclude un-scorable eval items whose gold returns nothing on the
    current endpoint (Wikidata drift / statements missing from, e.g., a
    truthy-only index), where an empty prediction would otherwise falsely
    "match" an empty gold and inflate accuracy.
    """
    norm = normalize_results(raw)
    if isinstance(norm, bool):
        return False
    return len(norm) == 0


class WikidataExecutor:
    def __init__(
        self,
        backend: str | None = None,
        endpoint: str | None = None,
        timeout: int | None = None,
        user_agent: str | None = None,
    ):
        self.backend = (backend or config.SPARQL_EXECUTOR).lower()
        self.endpoint = endpoint or config.SPARQL_ENDPOINTS.get(
            self.backend, config.SPARQL_ENDPOINTS["wdqs"]
        )
        self.timeout = timeout if timeout is not None else config.SPARQL_TIMEOUT_SECONDS
        self.user_agent = user_agent or config.SPARQL_USER_AGENT

    def execute(self, sparql: str) -> tuple[str, Any]:
        """
        Execute SPARQL. Returns (status, results).

        status: "success" or "error: ..."
        results: SPARQL JSON dict, bool for ASK, or None on error
        """
        if not sparql or not str(sparql).strip():
            return "error: empty query", None

        query = ensure_prefixes(str(sparql).strip())
        try:
            if self.backend == "qlever":
                return self._execute_qlever(query)
            return self._execute_wdqs(query)
        except Exception as e:
            return f"error: {type(e).__name__}: {e}", None

    def _execute_wdqs(self, query: str) -> tuple[str, Any]:
        # WDQS accepts GET with query= or POST form-urlencoded
        data = urlencode({"query": query, "format": "json"}).encode("utf-8")
        req = Request(
            self.endpoint,
            data=data,
            headers={
                "Accept": "application/sparql-results+json, application/json",
                "User-Agent": self.user_agent,
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
            parsed = json.loads(body)
            return "success", parsed
        except HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            return f"error: HTTP {e.code}: {detail}", None
        except URLError as e:
            return f"error: URL error: {e.reason}", None

    def _execute_qlever(self, query: str) -> tuple[str, Any]:
        # QLever SPARQL endpoint: GET ?query=  or POST
        # Prefer same form POST as WDQS for consistency.
        data = urlencode({"query": query}).encode("utf-8")
        url = self.endpoint.rstrip("/")
        # Allow either base URL or full /sparql path
        if not url.endswith("/sparql") and "/api" not in url:
            # Try common QLever path; many setups expose root as SPARQL endpoint
            sparql_url = url
        else:
            sparql_url = url

        req = Request(
            sparql_url,
            data=data,
            headers={
                "Accept": "application/sparql-results+json, application/json",
                "User-Agent": self.user_agent,
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
            parsed = json.loads(body)
            # QLever sometimes wraps differently; normalize to SPARQL JSON if needed
            if "results" in parsed or "boolean" in parsed or "head" in parsed:
                return "success", parsed
            # Fallback: treat as success with empty bindings if unrecognized
            return "success", parsed
        except HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            return f"error: HTTP {e.code}: {detail}", None
        except URLError as e:
            return f"error: URL error: {e.reason}", None

    def execute_with_retries(self, sparql: str, retries: int = 2, backoff: float = 1.5):
        last_status, last_results = "error: not attempted", None
        for attempt in range(retries + 1):
            last_status, last_results = self.execute(sparql)
            if last_status == "success":
                return last_status, last_results
            if attempt < retries:
                time.sleep(backoff ** attempt)
        return last_status, last_results


def get_default_executor() -> WikidataExecutor:
    return WikidataExecutor()
