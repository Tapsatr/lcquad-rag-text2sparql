# FinetuneKGQA — LC-QuAD 2.0 SPARQL Fine-tuning

Sibling project to the BIRD NL-to-SQL pipeline. Fine-tunes an LLM to generate **Wikidata SPARQL** for [LC-QuAD 2.0](https://github.com/AskNowQA/LC-QuAD2.0) (~19k train / ~5k test).

## Pipeline overview

1. **Data prep** — download LC-QuAD, parse gold QIDs/PIDs, build property/entity chunks  
2. **Retrieval** — (Phase 2) embedding + FAISS + reranker over Wikidata chunks  
3. **LLM fine-tune** — Unsloth LoRA with oracle-injected / retrieved context  
4. **Eval** — vLLM generation + voting + SPARQL execution accuracy on QLever  

### Phase 1 (MVP, no embedding)

Gold QIDs/PIDs from `sparql_wikidata` are injected into prompts. Establishes the linking ceiling.

### Phase 2 (realistic retrieval)

Set `BYPASS_EMBEDDING_ONLY = False` in `config.py` after building FAISS indexes (options 5 + 7). Train with hybrid oracle injection; evaluate retrieval-only.

## Environment

Supported path is the Docker/OpenShift image (`Dockerfile`). Do **not** expect
`pip install -r requirements.txt` alone to run LLM training or vLLM serving:

| Layer | Where | Notes |
|-------|--------|--------|
| Base Python deps | `requirements.txt` | data prep, embedding/reranker, eval helpers |
| Training stack | Dockerfile (after requirements) | `transformers@v5.5.0` + `huggingface-hub==1.24.0`, then `unsloth` (+ CUDA wheels) |
| Serving | `/app/venv-vllm` in Dockerfile | isolated; conflicts with Unsloth if mixed |

Local setup must mirror that order (and keep vLLM in its own venv).

## Quick start

```bash
python run_project.py          # interactive menu
python run_project.py 1        # download + gold links
python run_project.py 2        # Wikidata chunks
python run_project.py 20       # SPARQL executor smoke test

# GPU stages (expensive — approve intentionally; run_project.py does not gate)
python run_project.py 8        # train LLM
./serve_vllm.sh                # start vLLM before eval
python run_project.py 10 -- --oracle
```

Phase 1 orchestrator (`--i-approve-gpu` required for reranker/train/eval):

```bash
python scripts/run_phase1.py --dry-run
python scripts/run_phase1.py --up-to chunks --skip-smoke   # download + chunks (no QLever)
python scripts/run_phase1.py --up-to train --skip-reranker --i-approve-gpu
./serve_vllm.sh                                           # start before eval
python scripts/run_phase1.py --up-to eval --skip-reranker --i-approve-gpu
```

## Config

Single source of truth: [`config.py`](config.py)

| Key | Role |
|-----|------|
| `MODELS` | LLM, embedding, reranker |
| `PATHS` | LC-QuAD JSON, chunks, adapters, eval CSV |
| `USE_ORACLE_LINKS` | Training: inject gold QIDs/PIDs. Eval: off by default; pass `--oracle` / `--oracle-links` |
| `BYPASS_EMBEDDING_ONLY` | Phase 1 skip FAISS |
| `SPARQL_EXECUTOR` | `qlever` (primary) / `wdqs` (smoke) |
| `RAG_PARAMS` | `top_k_properties`, `top_k_entities` |
| `LLM_TRAINING_PARAMS` | LoRA + SFT profiles by model size |

## Menu options

| # | Stage |
|---|--------|
| 1 | Download LC-QuAD + parse gold links |
| 2 | Create Wikidata chunks |
| 5 | Fine-tune embedding (Phase 2) |
| 6 | Fine-tune reranker |
| 7 | Build FAISS indexes (Phase 2) |
| 8 | Fine-tune RAG LLM + merge |
| 10 | Validate via vLLM |
| 13 / 14 / 17 | Results / errors / cleanup blanks |
| 20 | Smoke-test SPARQL executor |

## Execution accuracy

Gold and predicted SPARQL are both executed on the **same** endpoint; answer sets are compared (bindings / ASK / COUNT). See [`docs/qlever_setup.md`](docs/qlever_setup.md).

## OpenShift

Same pattern as the BIRD project: system Python for training/eval, `/app/venv-vllm` for serving, PVC at `/data`.

```bash
./sync_to_pod.sh
./fetch_eval_from_pod.sh <run_name>
```

## Relation to BIRD Finetune

Reused: vLLM lifecycle, Unsloth LoRA training loop, voting/retry eval framework, OpenShift scripts.  
Replaced: SQL → SPARQL, SQLite → QLever, table chunks → entity/property chunks, embedding path enabled for Phase 2.
