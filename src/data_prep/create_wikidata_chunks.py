################################################################################
# create_wikidata_chunks.py
#
# Build reproducible Wikidata property + entity chunks for LC-QuAD 2.0.
# Analogous to BIRD's create_bird_native_chunks.py — no LLM descriptions.
#
# Chunk schema:
#   {
#     "chunk_id": "P31" | "Q42",
#     "chunk_type": "property" | "entity",
#     "corpus": "property" | "entity",   # for RAGManager two-corpus retrieval
#     "label": "...",
#     "content": "..."                   # text embedded / reranked / injected
#   }
#
# Sources:
#   1. Gold QIDs/PIDs from train+test *_with_links.json
#   2. Wikidata wbgetentities API for labels / aliases / descriptions / datatype
#
# Outputs:
#   property_chunks.json, entity_chunks.json, wikidata_chunks.json (combined)
#   Also syncs combined file into rag_components_specialist/ when present.
################################################################################

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

import config

WB_API = "https://www.wikidata.org/w/api.php"
BATCH_SIZE = 50  # wbgetentities hard max per request
USER_AGENT = "FinetuneKGQA/0.1 (LC-QuAD chunk builder; research)"
SLEEP_BETWEEN_BATCHES = 0.5
MAX_ATTEMPTS = 6
MAX_BACKOFF_SECONDS = 60
# Persistent cache on the PVC so re-runs resume (only fetch missing ids) and a
# rate-limited/interrupted run never loses resolved metadata.
CACHE_PATH = os.path.join(config.DATA_DIR, "wikidata_meta_cache.json")


def _load_cache() -> dict[str, dict]:
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            print(f"  (ignoring unreadable cache at {CACHE_PATH})")
    return {}


def _save_cache(cache: dict) -> None:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)


def _load_ids_from_links_files() -> tuple[set[str], set[str]]:
    entities: set[str] = set()
    properties: set[str] = set()
    for path_key in ("lcquad_train_with_links", "lcquad_test_with_links"):
        path = Path(config.PATHS[path_key])
        if not path.exists():
            print(f"WARNING: {path} not found. Run download_lcquad.py first.")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for sample in data:
            entities.update(sample.get("gold_entities") or [])
            properties.update(sample.get("gold_properties") or [])
    return entities, properties


def _fetch_entities_batch(ids: list[str], lang: str = "en") -> dict:
    """Call wbgetentities for a batch of Q/P ids. Returns entities dict.

    Raises urllib HTTPError/URLError (with Retry-After preserved on the error)
    so the caller can back off appropriately.
    """
    params = {
        "action": "wbgetentities",
        "ids": "|".join(ids),
        "props": "labels|aliases|descriptions|datatype",
        "languages": lang,
        "format": "json",
        "maxlag": "5",  # be a polite API citizen
    }
    url = WB_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("entities") or {}


def _parse_entity(ent: dict) -> dict:
    label = (ent.get("labels") or {}).get("en", {}).get("value", "")
    desc = (ent.get("descriptions") or {}).get("en", {}).get("value", "")
    aliases = [
        a.get("value", "")
        for a in (ent.get("aliases") or {}).get("en", [])
        if a.get("value")
    ]
    return {
        "label": label,
        "description": desc,
        "aliases": aliases,
        "datatype": ent.get("datatype") or "",
    }


def _backoff_seconds(err: Exception, attempt: int) -> float:
    """Honor Retry-After on 429/503; otherwise exponential backoff."""
    retry_after = None
    if isinstance(err, urllib.error.HTTPError) and err.headers:
        retry_after = err.headers.get("Retry-After")
    if retry_after and str(retry_after).strip().isdigit():
        return min(float(retry_after), MAX_BACKOFF_SECONDS)
    return min(2.0 ** attempt, MAX_BACKOFF_SECONDS)


def fetch_all_metadata(ids: set[str]) -> dict[str, dict]:
    """Fetch metadata with batching, exponential backoff, and a resumable cache.

    Resolved ids (found or confirmed-missing) are cached to CACHE_PATH, so a
    re-run only fetches what is still outstanding. Batches that exhaust all
    retries are left uncached and simply retried on the next run.
    """
    id_list = sorted(ids)
    cache = _load_cache()

    to_fetch = [i for i in id_list if i not in cache]
    cached_n = len(id_list) - len(to_fetch)
    print(
        f"Fetching Wikidata metadata for {len(id_list)} ids "
        f"({cached_n} cached, {len(to_fetch)} to fetch)..."
    )

    failed: list[str] = []
    n_batches = (len(to_fetch) + BATCH_SIZE - 1) // BATCH_SIZE
    for bi in range(n_batches):
        batch = to_fetch[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE]
        ok = False
        for attempt in range(MAX_ATTEMPTS):
            try:
                entities = _fetch_entities_batch(batch)
                for eid in batch:
                    ent = entities.get(eid)
                    if not ent or ent.get("missing") is not None:
                        cache[eid] = {"_missing": True, "label": "", "description": "",
                                      "aliases": [], "datatype": ""}
                    else:
                        cache[eid] = _parse_entity(ent)
                ok = True
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                wait = _backoff_seconds(e, attempt)
                print(f"  batch {bi + 1}/{n_batches} attempt {attempt + 1}/{MAX_ATTEMPTS} "
                      f"failed ({e}); retrying in {wait:.0f}s")
                time.sleep(wait)
        if not ok:
            failed.extend(batch)
            print(f"  batch {bi + 1}/{n_batches} gave up (will retry on next run)")
        if bi % 20 == 0:
            _save_cache(cache)
            print(f"  ... {min((bi + 1) * BATCH_SIZE, len(to_fetch))}/{len(to_fetch)}")
        time.sleep(SLEEP_BETWEEN_BATCHES)

    _save_cache(cache)

    meta: dict[str, dict] = {}
    for eid in id_list:
        c = cache.get(eid)
        if c and not c.get("_missing"):
            meta[eid] = {k: c[k] for k in ("label", "description", "aliases", "datatype")}

    resolved = sum(1 for eid in id_list if eid in cache)
    print(f"Resolved {resolved}/{len(id_list)} ids (metadata for {len(meta)}).")
    if failed:
        print(f"WARNING: {len(failed)} ids still unresolved — re-run option 2 to "
              f"fetch just those (cache makes it fast).")
    return meta


def build_property_chunk(pid: str, meta: dict) -> dict:
    label = meta.get("label") or pid
    desc = meta.get("description") or ""
    aliases = meta.get("aliases") or []
    datatype = meta.get("datatype") or "unknown"
    alias_str = ", ".join(aliases[:8]) if aliases else "(none)"

    content = (
        f"/* Property: {pid} | {label} | datatype={datatype} */\n"
        f"PID: {pid}\n"
        f"Label: {label}\n"
        f"Aliases: {alias_str}\n"
        f"Description: {desc}\n"
        f"Datatype: {datatype}\n"
        f"Usage: wdt:{pid} (truthy), p:{pid} / ps:{pid} (statement)"
    )
    return {
        "chunk_id": pid,
        "chunk_type": "property",
        "corpus": "property",
        "table_name": pid,  # alias for BIRD-shaped helpers
        "db_id": "wikidata",
        "label": label,
        "content": content,
    }


def build_entity_chunk(qid: str, meta: dict) -> dict:
    label = meta.get("label") or qid
    desc = meta.get("description") or ""
    aliases = meta.get("aliases") or []
    alias_str = ", ".join(aliases[:8]) if aliases else "(none)"

    content = (
        f"/* Entity: {qid} | {label} */\n"
        f"QID: {qid}\n"
        f"Label: {label}\n"
        f"Aliases: {alias_str}\n"
        f"Description: {desc}\n"
        f"URI: wd:{qid}"
    )
    return {
        "chunk_id": qid,
        "chunk_type": "entity",
        "corpus": "entity",
        "table_name": qid,
        "db_id": "wikidata",
        "label": label,
        "content": content,
    }


def _stub_meta(eid: str) -> dict:
    return {"label": eid, "description": "", "aliases": [], "datatype": ""}


def main():
    entities, properties = _load_ids_from_links_files()
    if not entities and not properties:
        print("ERROR: No gold IDs found. Run: python run_project.py 1")
        sys.exit(1)

    print(f"Unique gold entities: {len(entities)}")
    print(f"Unique gold properties: {len(properties)}")

    all_ids = entities | properties
    meta = fetch_all_metadata(all_ids)

    property_chunks = [
        build_property_chunk(pid, meta.get(pid, _stub_meta(pid)))
        for pid in sorted(properties)
    ]
    entity_chunks = [
        build_entity_chunk(qid, meta.get(qid, _stub_meta(qid)))
        for qid in sorted(entities)
    ]
    combined = property_chunks + entity_chunks

    prop_path = Path(config.PATHS["property_chunks"])
    ent_path = Path(config.PATHS["entity_chunks"])
    combined_path = Path(config.PATHS["chunks_file"])

    for path, data, label in (
        (prop_path, property_chunks, "property"),
        (ent_path, entity_chunks, "entity"),
        (combined_path, combined, "combined"),
    ):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Wrote {len(data)} {label} chunks -> {path}")

    # Sync into rag_components_specialist for training/eval
    dest_dir = Path(config.PATHS["rag_components_specialist"])
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "schema_chunks.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    print(f"Synced combined chunks -> {dest}")

    # Also keep split files for two-corpus retrieval
    with open(dest_dir / "property_chunks.json", "w", encoding="utf-8") as f:
        json.dump(property_chunks, f, ensure_ascii=False, indent=2)
    with open(dest_dir / "entity_chunks.json", "w", encoding="utf-8") as f:
        json.dump(entity_chunks, f, ensure_ascii=False, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
