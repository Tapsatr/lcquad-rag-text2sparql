# Phase 2 — Realistic Retrieval

After Phase 1 establishes the oracle-linking ceiling:

1. Fine-tune embedding: `python run_project.py 5`
2. Fine-tune reranker (if not already): `python run_project.py 6`
3. Build per-corpus FAISS indexes: `python run_project.py 7`
4. In `config.py` set:
   - `BYPASS_EMBEDDING_ONLY = False`
   - Keep `USE_ORACLE_LINKS = True` for **training** (hybrid oracle injection in `finetune_rag.py`)
5. Clear cached dataset: `CLEAR_CACHE=1 python run_project.py 8`
6. For **eval**, run without `--oracle` and preferably with `--no-oracle-links` so only retrieved candidates are shown:

```bash
./serve_vllm.sh
python run_project.py 10 -- --no-oracle-links --num-votes 10
```

Compare execution accuracy to the Phase 1 `--oracle` ceiling.

## Two-corpus retrieval

`RAGManager` maintains separate BM25 (+ FAISS) indexes for:

- `property` — PIDs (~gold set or full property dump)
- `entity` — QIDs (gold set in MVP chunks; expand later)

`top_k_properties` / `top_k_entities` are configured in `config.RAG_PARAMS`.
