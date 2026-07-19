################################################################################
# Embedding fine-tune for LC-QuAD (Phase 2 retrieval).
#
# Triplets: (question, positive entity/property chunk, hard negatives)
################################################################################

import json
import os
import random
from collections import defaultdict

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

import config

base_model_name = config.MODELS["base_embedding"]
new_model_name = config.MODELS["embedding"]
chunks_file_path = config.PATHS["chunks_file"]
train_path = config.PATHS["lcquad_train_with_links"]
params = config.FINETUNE_EMBEDDING_PARAMS
num_train_epochs = params["epochs"]
train_batch_size = params["batch_size"]
max_sequence_length = params["max_seq_length"]
evaluation_split = params["eval_split"]
MAX_HARD_NEGATIVES = 3


def _get_query_prompt(model):
    if hasattr(model, "prompts") and "query" in model.prompts:
        return model.prompts["query"]
    return ""


def create_embedding_training_data(questions_path, chunks_path, eval_split, query_prompt=""):
    print("--- Generating embedding triplets ---")
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    by_id = {}
    by_corpus = defaultdict(list)
    for c in chunks:
        cid = c.get("chunk_id") or c.get("table_name")
        corpus = c.get("corpus") or (
            "property" if str(cid).upper().startswith("P") else "entity"
        )
        if cid:
            by_id[cid] = c
            by_corpus[corpus].append(c)

    with open(questions_path, "r", encoding="utf-8") as f:
        examples = json.load(f)

    samples = []
    for ex in examples:
        q = ex.get("question")
        if not q:
            continue
        query = f"{query_prompt}{q}" if query_prompt else q
        gold_ids = list(ex.get("gold_properties") or []) + list(ex.get("gold_entities") or [])
        for gid in gold_ids:
            pos = by_id.get(gid)
            if not pos:
                continue
            corpus = pos.get("corpus", "entity")
            neg_pool = [c for c in by_corpus[corpus] if c.get("chunk_id") not in gold_ids]
            negs = random.sample(neg_pool, min(MAX_HARD_NEGATIVES, len(neg_pool)))
            texts = [query, pos["content"]] + [n["content"] for n in negs]
            samples.append(InputExample(texts=texts))

    random.shuffle(samples)
    split_idx = int(len(samples) * (1 - eval_split))
    print(f"Train triplets: {split_idx}, eval: {len(samples) - split_idx}")
    return samples[:split_idx], samples[split_idx:]


def main():
    if not os.path.exists(chunks_file_path):
        print(f"ERROR: {chunks_file_path} missing. Run create_wikidata_chunks.py first.")
        return
    if not os.path.exists(train_path):
        print(f"ERROR: {train_path} missing. Run download_lcquad.py first.")
        return

    print(f"Loading embedding model: {base_model_name}")
    model = SentenceTransformer(base_model_name, trust_remote_code=True)
    model.max_seq_length = max_sequence_length
    query_prompt = _get_query_prompt(model)

    train_samples, eval_samples = create_embedding_training_data(
        train_path, chunks_file_path, evaluation_split, query_prompt
    )
    if not train_samples:
        print("ERROR: no training samples.")
        return

    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=train_batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    print(f"Training for {num_train_epochs} epoch(s)...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_train_epochs,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=new_model_name,
        show_progress_bar=True,
    )
    print(f"Embedding model saved to {new_model_name}")


if __name__ == "__main__":
    main()
