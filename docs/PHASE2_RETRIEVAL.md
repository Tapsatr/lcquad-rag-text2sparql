# Phase 2 — Realistic Retrieval

After Phase 1 establishes the oracle-linking ceiling:

1. Fine-tune embedding: `python run_project.py 5`
2. Fine-tune reranker (if not already): `python run_project.py 6`
3. Build per-corpus FAISS indexes: `python run_project.py 7`
4. In `config.py` set:
   - `BYPASS_EMBEDDING_ONLY = False`
   - Keep `USE_ORACLE_LINKS = True` for **training** (hybrid oracle injection in `finetune_rag.py`)
5. Retrain LLM: `python run_project.py 8`
   - Train-dataset cache is fingerprinted (`BYPASS_EMBEDDING_ONLY`, `USE_ORACLE_LINKS`, RAG top-k, chunks file). Switching Phase 1 → Phase 2 auto-invalidates the old oracle-only cache (new `cached_rag_dataset_*_<fp>` dir + `.cache_meta.json` sidecar).
   - Optional force wipe: `CLEAR_CACHE=1 python run_project.py 8`
6. For **eval**, retrieval-only is the default: `USE_ORACLE_LINKS` starts `False` in `validate_vllm.py` and does **not** inherit the training default from `config.py`. Do **not** pass `--oracle` or `--oracle-links` (those opt gold links back in). `--no-oracle-links` is optional and only needed to force-off if you also passed an oracle flag:

```bash
./serve_vllm.sh
python run_project.py 10 -- --num-votes 10
```

Compare execution accuracy to the Phase 1 `--oracle` ceiling.

## Two-corpus retrieval

`RAGManager` maintains separate BM25 (+ FAISS) indexes for:

- `property` — PIDs (~gold set or full property dump)
- `entity` — QIDs (gold set in MVP chunks; expand later)

`top_k_properties` / `top_k_entities` are configured in `config.RAG_PARAMS`.
