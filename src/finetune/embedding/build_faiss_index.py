################################################################################
# Build FAISS indexes for property and entity corpora (Phase 2).
#
# Outputs under rag_components_specialist/:
#   property_index.faiss, entity_index.faiss
#   property_chunks.json, entity_chunks.json, schema_chunks.json
#   retriever_index.faiss (combined, optional convenience)
################################################################################

import json
import os
import shutil
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config

chunks_file_path = config.PATHS["chunks_file"]


def _encode_and_index(model, chunks, out_path: Path):
    if not chunks:
        print(f"  Skipping empty corpus -> {out_path}")
        return
    print(f"  Encoding {len(chunks)} chunks...")
    embeddings = model.encode(
        [c["content"] for c in chunks],
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, str(out_path))
    print(f"  Wrote {out_path}")


def build_faiss(embedding_model_name, output_path: Path):
    print("\n" + "=" * 50)
    print(f"Building FAISS indexes with: {embedding_model_name}")
    print(f"Output: {output_path}")
    output_path.mkdir(parents=True, exist_ok=True)

    prop_path = Path(config.PATHS["property_chunks"])
    ent_path = Path(config.PATHS["entity_chunks"])
    combined_path = Path(chunks_file_path)

    if prop_path.exists() and ent_path.exists():
        with open(prop_path, "r", encoding="utf-8") as f:
            property_chunks = json.load(f)
        with open(ent_path, "r", encoding="utf-8") as f:
            entity_chunks = json.load(f)
    else:
        with open(combined_path, "r", encoding="utf-8") as f:
            all_chunks = json.load(f)
        property_chunks = [c for c in all_chunks if c.get("corpus") == "property"]
        entity_chunks = [c for c in all_chunks if c.get("corpus") == "entity"]

    combined = property_chunks + entity_chunks

    model = SentenceTransformer(
        str(embedding_model_name),
        model_kwargs={"attn_implementation": "eager"},
        trust_remote_code=True,
    )
    model.max_seq_length = config.FINETUNE_EMBEDDING_PARAMS["max_seq_length"]

    _encode_and_index(model, property_chunks, output_path / "property_index.faiss")
    _encode_and_index(model, entity_chunks, output_path / "entity_index.faiss")
    _encode_and_index(model, combined, output_path / "retriever_index.faiss")

    with open(output_path / "property_chunks.json", "w", encoding="utf-8") as f:
        json.dump(property_chunks, f, ensure_ascii=False, indent=2)
    with open(output_path / "entity_chunks.json", "w", encoding="utf-8") as f:
        json.dump(entity_chunks, f, ensure_ascii=False, indent=2)
    with open(output_path / "schema_chunks.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)
    print("Chunk JSON synced into RAG components dir.")


def main():
    print("--- Building FAISS indexes for LC-QuAD ---")
    if not os.path.exists(chunks_file_path):
        print(f"ERROR: {chunks_file_path} not found. Run create_wikidata_chunks.py first.")
        return

    models_to_process = [
        config.MODELS["base_embedding"],
        config.MODELS["embedding"],
    ]
    for model_name in models_to_process:
        if "specialist" in str(model_name):
            if not os.path.exists(model_name):
                print(f"Skipping specialist (not trained yet): {model_name}")
                continue
            output_path = Path(config.PATHS["rag_components_specialist"])
        else:
            output_path = Path(config.PATHS["rag_components_base"])
        build_faiss(model_name, output_path)

    print("\nAll FAISS indexes built.")


if __name__ == "__main__":
    main()
