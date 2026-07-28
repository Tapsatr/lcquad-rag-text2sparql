# Phase 1 — Gold-Oracle Ceiling

Validates the full loop **without** embedding/FAISS. Gold QIDs/PIDs from `sparql_wikidata` are injected into prompts (`USE_ORACLE_LINKS=True`, `BYPASS_EMBEDDING_ONLY=True`).

## Prerequisites

- Pod with GPU; PVC mounted at `/data` (shared `bird-model-storage`, ~400 GB)
- QLever Wikidata endpoint (see [`qlever_setup.md`](qlever_setup.md)); WDQS only for tiny smoke tests
- Explicit approval before GPU training / full eval

## Storage sequencing (order matters)

The QLever truthy index (~185–200 GB) + 27B base (~54 GB) + merged model (~54 GB) must coexist. Never hold the index build and models in flight at the same time:

1. Free space (e.g. delete old BIRD data) before indexing.
2. Build the truthy QLever index, then `rm latest-truthy.nt.gz` immediately after `qlever index` succeeds.
3. Train the LLM (option 8) — writes LoRA adapter + merged model.
4. Optionally delete the base HF cache after merge if you need space.
5. Serve + eval (`serve_vllm.sh`, option 10).

Monitor with `df -h /data`. Full Wikidata (~500 GB index) does not fit; truthy only.

## Steps

```bash
export SPARQL_EXECUTOR=qlever
export QLEVER_ENDPOINT=http://localhost:7019
python run_project.py 20           # smoke-test executor

python run_project.py 1            # download LC-QuAD + gold links
python run_project.py 2            # Wikidata chunks

python run_project.py 8            # train LLM (expensive GPU)
./serve_vllm.sh
python run_project.py 10 -- --oracle --num-votes 10

python run_project.py 13           # results
python run_project.py 14           # errors
```

Or use the orchestrator (`scripts/run_phase1.py`) — see the [README](../readme.md#quick-start). Stages: `executor_smoke` → `download` → `chunks` → `reranker` → `train` → `eval`. Pass `--skip-reranker` for oracle-only; GPU stages need `--i-approve-gpu`.

## Config

| Flag | Phase 1 | Notes |
|------|---------|-------|
| `USE_ORACLE_LINKS` | `True` | Training injection; eval uses `--oracle` |
| `BYPASS_EMBEDDING_ONLY` | `True` | Skip FAISS |
| `SPARQL_EXECUTOR` | `qlever` | Self-hosted endpoint |

Expected outcome: execution accuracy with perfect linking — the ceiling for Phase 2.
