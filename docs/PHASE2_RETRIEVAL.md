# Phase 2 — Realistic Retrieval

After Phase 1 establishes the oracle-linking ceiling:

1. Fine-tune embedding: `python run_project.py 5`
2. Fine-tune reranker (if not already): `python run_project.py 6`
3. Build per-corpus FAISS indexes: `python run_project.py 7`
4. Set `BYPASS_EMBEDDING_ONLY = False` in `config.py`. Leave `USE_ORACLE_LINKS = True` (training only).
5. Retrain LLM: `python run_project.py 8`  
   Switching Phase 1 → 2 invalidates the train-dataset cache automatically (fingerprint includes bypass/oracle/top-k/chunks). Force wipe with `CLEAR_CACHE=1` if needed.
6. Eval without `--oracle` (retrieval-only):

```bash
./serve_vllm.sh
python run_project.py 10 -- --num-votes 10
```

Compare execution accuracy to the Phase 1 `--oracle` ceiling.

## Two-corpus retrieval

`RAGManager` keeps separate BM25 (+ FAISS) indexes for properties (PIDs) and entities (QIDs). Tunables: `top_k_properties` / `top_k_entities` in `config.RAG_PARAMS`.
