################################################################################
# Reranker fine-tuning for LC-QuAD 2.0 (entity/property chunks).
#
# Positive: gold QIDs/PIDs from sparql_wikidata
# Negatives: random other entities/properties from the chunk corpus
################################################################################

import json
import os
import random
import shutil
from collections import defaultdict

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

import config

base_model_name = config.MODELS["base_reranker"]
new_model_name = config.MODELS["reranker"]
train_path = config.PATHS["lcquad_train_with_links"]
chunks_file_path = config.PATHS["chunks_file"]
params = config.FINETUNE_RERANKER_PARAMS
num_train_epochs = params["epochs"]
train_batch_size = params["batch_size"]
negatives_per_positive = params["negatives_per_positive"]


def sync_chunks_to_rag_components(chunks_path):
    dest_dir = config.PATHS["rag_components_specialist"]
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy2(chunks_path, os.path.join(dest_dir, "schema_chunks.json"))
    # Also copy split files if present
    for key, name in (
        ("property_chunks", "property_chunks.json"),
        ("entity_chunks", "entity_chunks.json"),
    ):
        src = config.PATHS.get(key)
        if src and os.path.exists(src):
            shutil.copy2(src, os.path.join(dest_dir, name))
    print(f"Synced chunks -> {dest_dir}")


def create_reranker_training_data(questions_path, chunks_path):
    print("--- Generating reranker training pairs ---")
    with open(chunks_path, "r", encoding="utf-8") as f:
        schema_chunks = json.load(f)

    by_corpus = defaultdict(dict)
    for chunk in schema_chunks:
        corpus = chunk.get("corpus") or (
            "property" if str(chunk.get("chunk_id", "")).startswith("P") else "entity"
        )
        cid = chunk.get("chunk_id") or chunk.get("table_name")
        if cid:
            by_corpus[corpus][cid] = chunk

    with open(questions_path, "r", encoding="utf-8") as f:
        examples = json.load(f)

    train_samples = []
    print(f"Building pairs from {len(examples)} examples...")

    for example in examples:
        question = example.get("question")
        if not question:
            continue
        gold_props = example.get("gold_properties") or []
        gold_ents = example.get("gold_entities") or []

        for pid in gold_props:
            chunk = by_corpus["property"].get(pid)
            if not chunk:
                continue
            train_samples.append(InputExample(texts=[question, chunk["content"]], label=1.0))
            prop_pool = [c for cid, c in by_corpus["property"].items() if cid not in gold_props]
            for neg in random.sample(prop_pool, min(negatives_per_positive, len(prop_pool))):
                train_samples.append(InputExample(texts=[question, neg["content"]], label=0.0))

        for qid in gold_ents:
            chunk = by_corpus["entity"].get(qid)
            if not chunk:
                continue
            train_samples.append(InputExample(texts=[question, chunk["content"]], label=1.0))
            ent_pool = [c for cid, c in by_corpus["entity"].items() if cid not in gold_ents]
            for neg in random.sample(ent_pool, min(negatives_per_positive, len(ent_pool))):
                train_samples.append(InputExample(texts=[question, neg["content"]], label=0.0))

    print(f"Generated {len(train_samples)} labeled pairs.")
    return train_samples


def main():
    if not os.path.exists(chunks_file_path):
        print(f"ERROR: chunks not found at {chunks_file_path}. Run create_wikidata_chunks.py first.")
        return
    if not os.path.exists(train_path):
        print(f"ERROR: train data not found at {train_path}. Run download_lcquad.py first.")
        return

    sync_chunks_to_rag_components(chunks_file_path)

    train_samples = create_reranker_training_data(train_path, chunks_file_path)
    if not train_samples:
        print("ERROR: no training pairs generated.")
        return

    print(f"Loading base reranker: {base_model_name}")
    model = CrossEncoder(base_model_name, max_length=config.RERANKER_MAX_LENGTH, num_labels=1)

    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=train_batch_size)
    warmup_steps = int(len(train_dataloader) * num_train_epochs * 0.1)

    print(f"Training for {num_train_epochs} epoch(s)...")
    model.fit(
        train_dataloader=train_dataloader,
        epochs=num_train_epochs,
        warmup_steps=warmup_steps,
        output_path=new_model_name,
        show_progress_bar=True,
    )
    print(f"Reranker saved to {new_model_name}")


if __name__ == "__main__":
    main()
