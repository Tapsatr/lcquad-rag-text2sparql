################################################################################
# RAG LLM Fine-Tuning for LC-QuAD 2.0 (SPARQL / Wikidata)
#
# Phase 1 (default): BYPASS_EMBEDDING_ONLY=True + USE_ORACLE_LINKS=True
#   Inject gold QIDs/PIDs as context; train Unsloth LoRA; merge for vLLM.
# Phase 2: set config.BYPASS_EMBEDDING_ONLY=False after FAISS indexes exist;
#   hybrid retrieval with oracle injection of gold links at train time.
################################################################################

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/.triton")

import config

if config.USE_UNSLOTH:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
else:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import get_peft_model, LoraConfig

import hashlib
import json
import random
import shutil

import faiss
import torch
from datasets import Dataset, DatasetDict, load_from_disk
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from src.utils.model_handlers import get_model_handler
from src.utils.rag_manager import RAGManager

model_name = config.MODELS["llm"]
embedding_model_name = config.MODELS["embedding"]
reranker_model_name = config.MODELS["reranker"]
train_data_path = config.PATHS["lcquad_train_with_links"]

global_rag_components_path = config.PATHS["rag_components_specialist"]
adapter_model_name = config.PATHS["adapter_model"]
merged_model_name = config.PATHS["merged_model"]
results_dir = config.PATHS["results_dir"]

INITIAL_K = config.RAG_PARAMS["initial_k"]
TOP_K_PROPS = config.RAG_PARAMS["top_k_properties"]
TOP_K_ENTS = config.RAG_PARAMS["top_k_entities"]
TRUNCATE_DIM = config.MRL_PARAMS["truncate_dim"]

LLM_MAX_LENGTH = 6000
RUN_ONLY_RAG = False
USE_4BIT_QUANTIZATION = False
RESUME_FROM_CHECKPOINT = False
TEST_MODE = False
TEST_DATA_LIMIT = 200
BYPASS_EMBEDDING_ONLY = config.BYPASS_EMBEDDING_ONLY


def _format_context_from_chunks(chunks) -> str:
    return RAGManager.reconstruct_context(chunks)


def _lookup_chunks(chunk_map, ids):
    out = []
    for cid in ids:
        if cid in chunk_map:
            out.append(chunk_map[cid])
    return out


def _format_training_prompt(question, sparql, context, tokenizer):
    user_prompt = f"""You are an expert Wikidata SPARQL programmer. Write a SPARQL query that answers the question using ONLY the entities and properties listed in the knowledge context below.

Provide your step-by-step reasoning inside <think></think> tags before writing the final SPARQL.

Knowledge context:
```
{context}
```

Question:
{question}"""

    assistant_content = f"```sparql\n{sparql}\n```"

    messages = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def _resolve_chunks_path():
    chunks_path = os.path.join(global_rag_components_path, "schema_chunks.json")
    if not os.path.exists(chunks_path):
        chunks_path = config.PATHS["chunks_file"]
    return chunks_path


def _chunks_file_fingerprint(chunks_path):
    """Stable short fingerprint of the chunks file used for RAG prompts."""
    if not os.path.exists(chunks_path):
        return "missing"
    st = os.stat(chunks_path)
    size = st.st_size
    # Prefer hashing the sorted chunk_id list (content identity without full re-read cost
    # on huge files). Fall back to sha256(first 1MB) + size + mtime.
    max_json_bytes = 50 * 1024 * 1024
    h = hashlib.sha256()
    if size <= max_json_bytes:
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            ids = sorted(
                str(c.get("chunk_id") or c.get("table_name") or "") for c in chunks
            )
            h.update("\n".join(ids).encode("utf-8"))
            h.update(f"\ncount={len(ids)}".encode("utf-8"))
            return h.hexdigest()[:12]
        except Exception:
            pass
    with open(chunks_path, "rb") as f:
        h.update(f.read(1024 * 1024))
    mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
    h.update(f"|{size}|{mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:12]


def _dataset_cache_meta():
    """Inputs that affect prepared train prompts — used to fingerprint the cache."""
    chunks_path = _resolve_chunks_path()
    return {
        "bypass_embedding_only": bool(BYPASS_EMBEDDING_ONLY),
        "use_oracle_links": bool(config.USE_ORACLE_LINKS),
        "top_k": config.RAG_PARAMS.get("top_k"),
        "top_k_properties": config.RAG_PARAMS.get("top_k_properties"),
        "top_k_entities": config.RAG_PARAMS.get("top_k_entities"),
        "chunks_path": os.path.abspath(chunks_path),
        "chunks_fp": _chunks_file_fingerprint(chunks_path),
    }


def _dataset_cache_fingerprint(meta=None):
    meta = meta if meta is not None else _dataset_cache_meta()
    # Exclude absolute path from the hash so relocating the repo doesn't bust cache;
    # chunks_fp already captures file identity.
    hash_payload = {k: v for k, v in meta.items() if k != "chunks_path"}
    raw = json.dumps(hash_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _cache_meta_path(cache_dir):
    # Sidecar next to the HF dataset directory (not inside it).
    return f"{cache_dir}.cache_meta.json"


def _remove_dataset_cache(cache_dir):
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    meta_path = _cache_meta_path(cache_dir)
    if os.path.exists(meta_path):
        os.remove(meta_path)


def _cache_meta_matches(cache_dir, expected_meta, expected_fp):
    meta_path = _cache_meta_path(cache_dir)
    if not os.path.exists(meta_path):
        print(f"Cache meta missing at '{meta_path}'; refusing stale cache.")
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            stored = json.load(f)
    except Exception as e:
        print(f"Cache meta unreadable ({e}); refusing cache.")
        return False
    stored_fp = stored.get("fingerprint")
    stored_meta = stored.get("meta") or {}
    expected_cmp = {k: v for k, v in expected_meta.items() if k != "chunks_path"}
    stored_cmp = {k: v for k, v in stored_meta.items() if k != "chunks_path"}
    if stored_fp != expected_fp or stored_cmp != expected_cmp:
        print(
            "Cache fingerprint mismatch — regenerating dataset.\n"
            f"  cached:    fp={stored_fp} meta={stored_cmp}\n"
            f"  expected:  fp={expected_fp} meta={expected_cmp}"
        )
        return False
    return True


def prepare_dataset(data_path, tokenizer, test_size=0.05):
    base_dir = (
        config.PATHS["cached_rag_dataset_test"] if TEST_MODE else config.PATHS["cached_rag_dataset"]
    )
    cache_meta = _dataset_cache_meta()
    cache_fp = _dataset_cache_fingerprint(cache_meta)
    cache_dir = f"{base_dir}_{cache_fp}"
    print(f"Dataset cache fingerprint: {cache_fp} ({cache_meta})")

    if os.environ.get("CLEAR_CACHE", "0").lower() in ("1", "true", "yes"):
        if os.path.exists(cache_dir) or os.path.exists(_cache_meta_path(cache_dir)):
            print(f"CLEAR_CACHE set — deleting '{cache_dir}' (+ sidecar meta)...")
            _remove_dataset_cache(cache_dir)

    if os.path.exists(cache_dir):
        if not _cache_meta_matches(cache_dir, cache_meta, cache_fp):
            print(f"Deleting mismatched cache '{cache_dir}'...")
            _remove_dataset_cache(cache_dir)
        else:
            print(f"Loading cached dataset from '{cache_dir}'...")
            try:
                dataset_dict = load_from_disk(cache_dir)
                print(
                    f"Loaded {len(dataset_dict['train'])} train / "
                    f"{len(dataset_dict['test'])} eval samples."
                )
                return dataset_dict["train"], dataset_dict["test"]
            except Exception as e:
                print(f"Cache load failed ({e}); regenerating...")
                _remove_dataset_cache(cache_dir)

    train_dataset, eval_dataset = _generate_rag_dataset(data_path, tokenizer, test_size)
    print(f"Saving dataset to '{cache_dir}'...")
    DatasetDict({"train": train_dataset, "test": eval_dataset}).save_to_disk(cache_dir)
    with open(_cache_meta_path(cache_dir), "w", encoding="utf-8") as f:
        json.dump({"fingerprint": cache_fp, "meta": cache_meta}, f, indent=2, sort_keys=True)
        f.write("\n")
    return train_dataset, eval_dataset


def _load_chunks():
    chunks_path = _resolve_chunks_path()
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    chunk_map = {}
    for c in chunks:
        cid = c.get("chunk_id") or c.get("table_name")
        if cid:
            chunk_map[cid] = c
    return chunks, chunk_map


def _generate_rag_dataset(data_path, tokenizer, test_size=0.05):
    print("\n--- Preparing LC-QuAD RAG dataset ---")
    chunks, chunk_map = _load_chunks()
    print(f"Loaded {len(chunks)} chunks ({len(chunk_map)} indexed by id).")

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Expand with paraphrases if configured
    expanded = []
    for sample in data:
        expanded.append(sample)
        if config.USE_PARAPHRASE_AUGMENTATION:
            para = sample.get("paraphrased_question")
            if para and str(para).strip() and str(para).strip() != sample.get("question"):
                clone = dict(sample)
                clone["question"] = str(para).strip()
                expanded.append(clone)
    data = expanded

    if TEST_MODE:
        print(f"TEST MODE: truncating to {TEST_DATA_LIMIT} samples.")
        random.seed(42)
        random.shuffle(data)
        data = data[:TEST_DATA_LIMIT]

    rag_manager = None
    if not BYPASS_EMBEDDING_ONLY:
        rag_manager = RAGManager(
            embedding_model_name, reranker_model_name, TRUNCATE_DIM, INITIAL_K
        )
        faiss_indexes = {}
        for corpus, fname in (
            ("property", "property_index.faiss"),
            ("entity", "entity_index.faiss"),
        ):
            path = os.path.join(global_rag_components_path, fname)
            if os.path.exists(path):
                faiss_indexes[corpus] = faiss.read_index(path)
        # Fall back to combined index
        combined_path = os.path.join(global_rag_components_path, "retriever_index.faiss")
        if not faiss_indexes and os.path.exists(combined_path):
            rag_manager.setup_retriever(chunks, faiss.read_index(combined_path))
        else:
            rag_manager.setup_retriever(chunks, faiss_indexes or None)
        rag_manager._load_reranker()
    elif not config.USE_ORACLE_LINKS:
        # Rerank-all properties path (entities still need oracle or retrieval)
        rag_manager = RAGManager(
            embedding_model_name, reranker_model_name, TRUNCATE_DIM, INITIAL_K
        )
        rag_manager.setup_retriever(chunks, faiss_indexes=None)
        rag_manager._load_reranker()

    print(f"Oracle links: {'ENABLED' if config.USE_ORACLE_LINKS else 'DISABLED'}")
    print(f"BYPASS_EMBEDDING_ONLY: {BYPASS_EMBEDDING_ONLY}")

    processed_samples = []
    stats = {
        "oracle_only": 0,
        "hybrid": 0,
        "retrieval_only": 0,
        "missing_chunks": 0,
    }

    for sample in data:
        question = sample["question"]
        sparql = sample.get("sparql") or sample.get("sparql_wikidata") or ""
        gold_entities = sample.get("gold_entities") or []
        gold_properties = sample.get("gold_properties") or []

        final_chunks = []
        seen = set()
        used_oracle = False
        used_retrieval = False

        if config.USE_ORACLE_LINKS:
            gold_chunks = _lookup_chunks(chunk_map, gold_properties + gold_entities)
            for c in gold_chunks:
                if c["content"] not in seen:
                    final_chunks.append(c)
                    seen.add(c["content"])
            used_oracle = True

        if not BYPASS_EMBEDDING_ONLY and rag_manager is not None:
            props, ents = rag_manager.retrieve_for_question(
                question, top_k_properties=TOP_K_PROPS, top_k_entities=TOP_K_ENTS
            )
            for c in props + ents:
                if len(final_chunks) >= config.RAG_PARAMS["top_k"]:
                    break
                if c["content"] not in seen:
                    final_chunks.append(c)
                    seen.add(c["content"])
            used_retrieval = True

        if used_oracle and used_retrieval:
            stats["hybrid"] += 1
        elif used_oracle:
            stats["oracle_only"] += 1
        elif used_retrieval:
            stats["retrieval_only"] += 1

        if not final_chunks:
            stats["missing_chunks"] += 1
            # Minimal stub so training doesn't crash
            context = (
                f"Entities: {', '.join(gold_entities)}\n"
                f"Properties: {', '.join(gold_properties)}"
            )
        else:
            context = _format_context_from_chunks(final_chunks)

        prompt = _format_training_prompt(question, sparql, context, tokenizer)
        processed_samples.append({"text": prompt, "uid": sample.get("uid", -1)})

    print("--- Dataset generation stats ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    processed_samples = check_prompt_lengths(processed_samples, tokenizer)

    train_samples, eval_samples = train_test_split(
        [{"text": s["text"]} for s in processed_samples],
        test_size=test_size,
        random_state=42,
    )

    if rag_manager is not None:
        rag_manager.unload_models()

    return Dataset.from_list(train_samples), Dataset.from_list(eval_samples)


def check_prompt_lengths(processed_samples, tokenizer_for_check):
    print("\n--- Prompt length diagnostic ---")
    sample_lengths = []
    long_prompts = 0
    max_len_observed = 0
    for i, sample in enumerate(processed_samples):
        n = len(tokenizer_for_check(sample["text"]).input_ids)
        sample_lengths.append(n)
        max_len_observed = max(max_len_observed, n)
        if n > LLM_MAX_LENGTH:
            long_prompts += 1
            if long_prompts <= 5:
                print(f"  [WARNING] Example {i} is too long: {n} tokens.")

    print(f"Total: {len(processed_samples)}; max={max_len_observed}; "
          f">{LLM_MAX_LENGTH}: {long_prompts}")
    valid = [s for s, length in zip(processed_samples, sample_lengths) if length <= LLM_MAX_LENGTH]
    filtered = len(processed_samples) - len(valid)
    if filtered:
        print(f"Filtered out {filtered} over-length samples.")
    return valid


def manage_directories(should_resume, results_dir_path, dirs_to_clean):
    if should_resume and os.path.exists(results_dir_path):
        print(f"RESUMING from '{results_dir_path}'.")
        return True
    print("STARTING FRESH: deleting old models/results.")
    for dir_path in dirs_to_clean:
        if os.path.exists(dir_path):
            print(f"Deleting: {dir_path}")
            shutil.rmtree(dir_path)
    return False


def main():
    dirs_to_clean = [merged_model_name, adapter_model_name, results_dir]
    should_resume = manage_directories(RESUME_FROM_CHECKPOINT, results_dir, dirs_to_clean)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    handler = get_model_handler(model_name)
    tokenizer = handler.prepare_tokenizer(tokenizer)
    tokenizer.padding_side = "right"

    train_dataset, eval_dataset = prepare_dataset(train_data_path, tokenizer)

    if RUN_ONLY_RAG:
        print("Diagnostic run complete (RUN_ONLY_RAG). Exiting.")
        return

    print(f"\nLoading LLM ({'Unsloth' if config.USE_UNSLOTH else 'HF'}): {model_name}")
    if config.USE_UNSLOTH:
        model, _ = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=LLM_MAX_LENGTH,
            dtype=torch.bfloat16,
            load_in_4bit=USE_4BIT_QUANTIZATION,
            trust_remote_code=True,
        )
    else:
        quantization_config = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            if USE_4BIT_QUANTIZATION
            else None
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quantization_config,
        )

    config_key = "4b"
    for key in config.LLM_TRAINING_PARAMS:
        if key in model_name.lower():
            config_key = key
            break
    model_config = config.LLM_TRAINING_PARAMS[config_key]
    print(f"Using training profile: {config_key}")
    patience = model_config.get("early_stopping_patience", 5)

    if config.USE_UNSLOTH:
        model = FastLanguageModel.get_peft_model(
            model,
            r=model_config["peft"]["r"],
            target_modules=model_config["peft"]["target_modules"],
            lora_alpha=model_config["peft"]["lora_alpha"],
            lora_dropout=0,
            bias=model_config["peft"]["bias"],
            use_gradient_checkpointing="unsloth",
        )
    else:
        lora_config = LoraConfig(
            r=model_config["peft"]["r"],
            target_modules=model_config["peft"]["target_modules"],
            lora_alpha=model_config["peft"]["lora_alpha"],
            lora_dropout=model_config["peft"]["lora_dropout"],
            bias=model_config["peft"]["bias"],
            task_type=model_config["peft"].get("task_type", "CAUSAL_LM"),
        )
        model = get_peft_model(model, lora_config)
        model.gradient_checkpointing_enable()

    training_args = SFTConfig(
        output_dir=results_dir,
        report_to="none",
        max_length=LLM_MAX_LENGTH,
        packing=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=3,
        **model_config["training"],
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )

    print("\n--- Starting LLM Training ---")
    trainer.train(resume_from_checkpoint=should_resume)

    print("Saving LoRA adapter...")
    trainer.model.save_pretrained(adapter_model_name)
    tokenizer.save_pretrained(adapter_model_name)

    print("\n--- Merging adapter ---")
    model.save_pretrained_merged(merged_model_name, tokenizer, save_method="merged_16bit")
    print(f"Merged model saved to '{merged_model_name}'")


if __name__ == "__main__":
    main()
