# Phase 1 End-to-End Run (Gold-Oracle Ceiling)

Phase 1 validates the full loop **without** embedding/FAISS retrieval. Gold QIDs/PIDs from `sparql_wikidata` are injected into prompts (`USE_ORACLE_LINKS=True`, `BYPASS_EMBEDDING_ONLY=True`).

## Prerequisites

- Pod with GPU (same stack as BIRD Finetune)
- PVC mounted at `/data` (shared `bird-model-storage`, ~400 GB total)
- QLever Wikidata endpoint **or** temporary WDQS for tiny smoke tests only
- Explicit approval before GPU training / full eval (expensive)

## Storage sequencing (shared ~400 GB PVC — order matters)

The QLever **truthy** index (~185–200 GB) + 27B base (~54 GB, already cached) +
merged model (~54 GB) must all coexist, so build in this order and never hold
the index build and the models in flight at the same time:

1. **Free space first.** Delete the old BIRD directory to maximize headroom
   before indexing (the index build is the tightest moment on disk).
2. **Build the truthy QLever index** (see `docs/qlever_setup.md`), then
   `rm latest-truthy.nt.gz` immediately after `qlever index` succeeds.
3. **Train the LLM** (option 8) — base is already in the HF cache; this writes
   the LoRA adapter + the merged model.
4. (Optional) delete the base cache after the merge if you need the space back.
5. **Serve + eval** (`serve_vllm.sh`, option 10).

Monitor with `df -h /data` throughout — full Wikidata (~500 GB index) does not
fit; truthy is the only option on this PVC.

## Steps

```bash
# 0) Infra
./scripts/serve_qlever.sh          # or use existing QLever
export SPARQL_EXECUTOR=qlever
export QLEVER_ENDPOINT=http://localhost:7019
python run_project.py 20           # smoke-test executor

# 1) Data
python run_project.py 1            # download LC-QuAD + parse gold links
python run_project.py 2            # Wikidata property/entity chunks (API)

# 2) Retrieval models (optional in Phase 1 — oracle does not need them)
# python run_project.py 6          # finetune reranker + sync chunks

# 3) LLM train  *** requires GPU approval ***
python run_project.py 8

# 4) Serve + eval  *** requires GPU approval ***
./serve_vllm.sh                    # wait until /v1/models is ready
python run_project.py 10 -- --oracle --num-votes 10
# or: python run_project.py 10 -- --oracle --stop-vllm-on-exit

# 5) Results
python run_project.py 13
python run_project.py 14
```

Non-interactive:

```bash
RUN_OPTION=1 python run_project.py
RUN_OPTION=2 python run_project.py
# ...
```

## Orchestrator script

```bash
python scripts/run_phase1.py --dry-run          # print plan only
python scripts/run_phase1.py --up-to data       # download + chunks only (safe)
python scripts/run_phase1.py --up-to train      # includes GPU train — needs approval
python scripts/run_phase1.py --up-to eval       # full ceiling run — needs approval
```

## Config knobs (`config.py`)

| Flag | Phase 1 value | Meaning |
|------|---------------|---------|
| `USE_ORACLE_LINKS` | `True` | Inject gold QIDs/PIDs |
| `BYPASS_EMBEDDING_ONLY` | `True` | Skip FAISS |
| `SPARQL_EXECUTOR` | `qlever` | Self-hosted endpoint |
| `USE_PARAPHRASE_AUGMENTATION` | `False` | Optional |

## Expected outcome

Execution accuracy on the LC-QuAD test split with perfect linking — the **ceiling** for Phase 2 retrieval work.
