"""
RAG manager for Wikidata KGQA.

Two global corpora (no db_id partitioning):
  - properties (~gold PIDs / full property set)
  - entities   (gold QIDs at Phase 1; larger index at Phase 2)

Phase 1 (BYPASS_EMBEDDING_ONLY): callers inject gold-oracle chunks directly.
Phase 2: hybrid BM25 + FAISS per corpus, then CrossEncoder rerank.
"""

from __future__ import annotations

import gc
import re
import threading
from collections import defaultdict

import torch
from langchain_community.docstore import InMemoryDocstore
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)
import config


class RAGManager:
    def __init__(self, embedding_model_name, reranker_model_name, truncate_dim, initial_k):
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.truncate_dim = truncate_dim
        self.initial_k = initial_k
        self.reranker_model = None
        self.reranker_tokenizer = None
        self.bm25_retrievers = {}  # corpus -> BM25Retriever
        self.faiss_retrievers = {}  # corpus -> FAISS retriever
        self._chunk_lists = {}  # corpus -> list[chunk]
        self._reranker_lock = threading.Lock()

    def _load_reranker(self):
        if self.reranker_model is not None:
            return
        with self._reranker_lock:
            if self.reranker_model is not None:
                return
            self._load_reranker_locked()

    def _load_reranker_locked(self):
        print("--- Loading Reranker Model ---")
        if "qwen" in self.reranker_model_name.lower() and "seq-cls" not in self.reranker_model_name.lower():
            print(f"Loading Qwen-style reranker: {self.reranker_model_name}")
            self.reranker_tokenizer = AutoTokenizer.from_pretrained(self.reranker_model_name)
            self.reranker_model = AutoModelForSequenceClassification.from_pretrained(
                self.reranker_model_name, torch_dtype=torch.bfloat16, device_map="auto"
            )
            self.reranker_model.eval()
        else:
            print(f"Loading CrossEncoder reranker: {self.reranker_model_name}")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.reranker_model = CrossEncoder(
                self.reranker_model_name,
                max_length=config.RERANKER_MAX_LENGTH,
                device=device,
                automodel_args={"torch_dtype": torch.bfloat16},
            )

    def _get_batch_size(self):
        if "bge" in self.reranker_model_name.lower():
            return 128
        if "qwen" in self.reranker_model_name.lower():
            return 32
        return 128

    def setup_retriever(self, schema_chunks, faiss_indexes=None):
        """
        Build BM25 (+ optional FAISS) retrievers for property and entity corpora.

        faiss_indexes: optional dict {"property": index, "entity": index}
                       or a single index over the combined schema_chunks list
                       (legacy). Prefer per-corpus indexes.
        """
        print("--- Building Hybrid Search Retrievers (BM25 + FAISS) per corpus ---")
        by_corpus = defaultdict(list)
        for i, chunk in enumerate(schema_chunks):
            corpus = chunk.get("corpus") or (
                "property" if str(chunk.get("chunk_id", "")).upper().startswith("P") else "entity"
            )
            by_corpus[corpus].append((i, chunk))

        hf_embeddings = None
        if faiss_indexes is not None and self.embedding_model_name:
            hf_embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"},
                encode_kwargs={
                    "normalize_embeddings": True,
                    "prompt_name": "query",
                    "truncate_dim": self.truncate_dim,
                },
            )

        for corpus, indexed_chunks in by_corpus.items():
            chunks = [c for _, c in indexed_chunks]
            self._chunk_lists[corpus] = chunks
            docs = [
                Document(
                    page_content=c["content"],
                    metadata={"index": local_i, "corpus": corpus, "chunk_id": c.get("chunk_id")},
                )
                for local_i, c in enumerate(chunks)
            ]
            retriever = BM25Retriever.from_documents(docs)
            retriever.k = self.initial_k
            self.bm25_retrievers[corpus] = retriever

            if faiss_indexes is not None and hf_embeddings is not None:
                # Prefer per-corpus index; fall back to None
                faiss_index = None
                if isinstance(faiss_indexes, dict):
                    faiss_index = faiss_indexes.get(corpus)
                elif corpus == "property" or len(by_corpus) == 1:
                    faiss_index = faiss_indexes

                if faiss_index is not None:
                    vs = FAISS(
                        embedding_function=hf_embeddings,
                        index=faiss_index,
                        docstore=InMemoryDocstore({str(i): d for i, d in enumerate(docs)}),
                        index_to_docstore_id={i: str(i) for i in range(len(docs))},
                    )
                    self.faiss_retrievers[corpus] = vs.as_retriever(
                        search_kwargs={"k": self.initial_k}
                    )

        print(f"  Corpora ready: {list(self.bm25_retrievers.keys())}")

    def retrieve_corpus(self, question: str, corpus: str, top_k: int | None = None):
        """Retrieve + rerank candidates for one corpus. Returns list of chunks."""
        if corpus not in self.bm25_retrievers and corpus not in self._chunk_lists:
            return []

        chunks = self._chunk_lists.get(corpus, [])
        if not chunks:
            return []

        # Candidate pool via BM25 (+ FAISS if available)
        candidates = {}
        if corpus in self.bm25_retrievers:
            for doc in self.bm25_retrievers[corpus].invoke(question):
                idx = doc.metadata["index"]
                candidates[chunks[idx]["content"]] = chunks[idx]

        if corpus in self.faiss_retrievers:
            for doc in self.faiss_retrievers[corpus].invoke(question):
                idx = doc.metadata["index"]
                candidates[chunks[idx]["content"]] = chunks[idx]

        if not candidates:
            # Fall back to all chunks (only safe for small property sets)
            candidates = {c["content"]: c for c in chunks}

        pool = list(candidates.values())
        if not self.reranker_model:
            self._load_reranker()

        pairs = [[question, c["content"]] for c in pool]
        scores = self._rerank(pairs)
        scored = sorted(zip(scores, pool), key=lambda x: x[0], reverse=True)
        k = top_k if top_k is not None else config.RAG_PARAMS.get("top_k", 12)
        return [c for _, c in scored[:k]]

    def retrieve_for_question(
        self,
        question: str,
        top_k_properties: int | None = None,
        top_k_entities: int | None = None,
    ):
        """Retrieve property + entity chunks for a question."""
        props = self.retrieve_corpus(
            question,
            "property",
            top_k=top_k_properties or config.RAG_PARAMS.get("top_k_properties", 12),
        )
        ents = self.retrieve_corpus(
            question,
            "entity",
            top_k=top_k_entities or config.RAG_PARAMS.get("top_k_entities", 12),
        )
        return props, ents

    def run_retrieval_and_reranking(self, data, schema_chunks):
        """
        Batch path used by embedding-enabled training.
        Expects each sample to have 'question'. Returns (docs_per_question, flat_scores)
        where docs_per_question[i] is the combined property+entity candidate pool.
        """
        if not self.reranker_model:
            self._load_reranker()

        # Ensure retrievers exist (BM25-only if FAISS not set up)
        if not self.bm25_retrievers:
            self.setup_retriever(schema_chunks, faiss_indexes=None)

        print("--- Running two-corpus retrieval and reranking... ---")
        docs_per_question = []
        all_rerank_pairs = []
        for sample in data:
            q = sample.get("retrieval_query") or sample["question"]
            props, ents = self.retrieve_for_question(q)
            # retrieve_for_question already reranks; expose as "docs" with dummy scores of 1.0
            combined = props + ents
            docs_per_question.append(combined)
            for chunk in combined:
                all_rerank_pairs.append([q, chunk["content"]])

        # Scores already applied inside retrieve; return uniform scores for API compat
        all_rerank_scores = [1.0] * len(all_rerank_pairs)
        return docs_per_question, all_rerank_scores

    def _rerank(self, all_rerank_pairs):
        if not all_rerank_pairs:
            return []
        print(f"Reranking {len(all_rerank_pairs)} pairs...")
        batch_size = self._get_batch_size()
        with self._reranker_lock:
            if isinstance(self.reranker_model, CrossEncoder):
                return self.reranker_model.predict(
                    all_rerank_pairs, batch_size=batch_size, show_progress_bar=True
                )
            all_scores = []
            with torch.no_grad():
                for i in range(0, len(all_rerank_pairs), batch_size):
                    batch = all_rerank_pairs[i : i + batch_size]
                    inputs = self.reranker_tokenizer(
                        [p[0] for p in batch],
                        [p[1] for p in batch],
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                        max_length=config.RERANKER_MAX_LENGTH,
                    ).to(self.reranker_model.device)
                    scores = self.reranker_model(**inputs).logits.sigmoid().squeeze(-1).cpu().tolist()
                    if isinstance(scores, float):
                        scores = [scores]
                    all_scores.extend(scores)
            return all_scores

    def unload_models(self):
        print("\nUnloading RAG models to free up VRAM...")
        self.bm25_retrievers.clear()
        self.faiss_retrievers.clear()
        self._chunk_lists.clear()
        self.reranker_tokenizer = None
        self.reranker_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("RAG models unloaded.")

    @staticmethod
    def find_used_ids(sparql: str, id_list):
        """Find which QIDs/PIDs from id_list appear in sparql."""
        used = set()
        sparql_upper = sparql.upper()
        for item in id_list:
            token = str(item).upper()
            pattern = r"(?<![A-Z0-9])" + re.escape(token) + r"(?![A-Z0-9])"
            if re.search(pattern, sparql_upper):
                used.add(item)
        return used

    # Alias for BIRD-shaped callers
    find_used_tables = find_used_ids

    @staticmethod
    def reconstruct_context(chunks, header: str = "Knowledge context") -> str:
        """Join chunk contents into a prompt section."""
        parts = []
        seen = set()
        # Properties first, then entities; stable sort by chunk_id
        sorted_chunks = sorted(
            chunks,
            key=lambda c: (
                0 if c.get("corpus") == "property" or str(c.get("chunk_id", "")).startswith("P") else 1,
                c.get("chunk_id", ""),
            ),
        )
        for chunk in sorted_chunks:
            content = chunk.get("content", "")
            if content and content not in seen:
                parts.append(content)
                seen.add(content)
        if not parts:
            return f"-- No relevant {header.lower()} found."
        return "\n\n".join(parts)

    # Alias for BIRD-shaped callers
    @staticmethod
    def reconstruct_final_schema(db_id, reranked_chunks):
        return RAGManager.reconstruct_context(reranked_chunks)
