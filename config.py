import os

# ==========================================================
#  Central Configuration — LC-QuAD 2.0 SPARQL / Wikidata KGQA
# ==========================================================

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# --- Model Configuration ---
USE_UNSLOTH = True

MODELS = {
    "llm": "Qwen/Qwen3.6-27B",
    "base_embedding": "Qwen/Qwen3-Embedding-0.6B",
    "base_reranker": "BAAI/bge-reranker-v2-m3",
    "embedding": os.path.join(DATA_DIR, "qwen3-embedding-lcquad-specialist"),
    "reranker": os.path.join(DATA_DIR, "bge-reranker-v2-m3-lcquad-specialist"),
}

llm_basename = MODELS["llm"].split("/")[-1].lower()

# --- Data and Component Paths ---
PATHS = {
    "lcquad_train": os.path.join(DATA_DIR, "lcquad", "train.json"),
    "lcquad_test": os.path.join(DATA_DIR, "lcquad", "test.json"),
    "lcquad_train_with_links": os.path.join(DATA_DIR, "lcquad", "train_with_links.json"),
    "lcquad_test_with_links": os.path.join(DATA_DIR, "lcquad", "test_with_links.json"),
    "property_chunks": os.path.join(PROJECT_ROOT, "property_chunks.json"),
    "entity_chunks": os.path.join(PROJECT_ROOT, "entity_chunks.json"),
    # Combined chunks file used by RAG (properties + entities)
    "chunks_file": os.path.join(PROJECT_ROOT, "wikidata_chunks.json"),
    "validation_file": os.path.join(DATA_DIR, "lcquad", "test_with_links.json"),
    "adapter_model": os.path.join(DATA_DIR, f"{llm_basename}-rag-lcquad-adapter"),
    "merged_model": os.path.join(DATA_DIR, f"{llm_basename}-rag-lcquad-merged"),
    "rag_components_specialist": os.path.join(PROJECT_ROOT, "rag_components_specialist"),
    "rag_components_base": os.path.join(PROJECT_ROOT, "rag_components_base"),
    "results_dir": os.path.join(PROJECT_ROOT, "results_rag_lcquad"),
    "evaluation_csv": os.path.join(DATA_DIR, "evaluation_results.csv"),
    "evaluation_csv_oracle": os.path.join(DATA_DIR, "evaluation_results_oracle.csv"),
    "cached_rag_dataset": os.path.join(DATA_DIR, f"cached_rag_dataset_{llm_basename}"),
    "cached_rag_dataset_test": os.path.join(DATA_DIR, f"cached_rag_dataset_test_{llm_basename}"),
    # Banerjee-style T5 SPARQL query-building baseline (baselines/t5/)
    "t5_baseline_data": os.path.join(DATA_DIR, "t5_baseline"),
    "t5_baseline_model": os.path.join(DATA_DIR, "t5-small-sparql-qb"),
    "t5_baseline_results": os.path.join(PROJECT_ROOT, "results_t5_baseline"),
}

# --- Fine-Tuning Parameters ---
FINETUNE_EMBEDDING_PARAMS = {
    "epochs": 1,
    "batch_size": 32,
    "max_seq_length": 2048,
    "eval_split": 0.1,
}

FINETUNE_RERANKER_PARAMS = {
    "epochs": 1,
    "batch_size": 32,
    "negatives_per_positive": 4,
}

# --- LLM Fine-Tuning Parameters ---
LLM_TRAINING_PARAMS = {
    "4b": {
        "early_stopping_patience": 2,
        "peft": {
            "lora_alpha": 64,
            "lora_dropout": 0.1,
            "r": 32,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "optim": "adamw_torch_fused",
            "eval_strategy": "steps",
            "eval_steps": 50,
            "save_strategy": "steps",
            "save_steps": 50,
            "logging_steps": 50,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "fp16": False,
            "bf16": True,
            "max_grad_norm": 0.3,
            "warmup_ratio": 0.06,
            "lr_scheduler_type": "cosine",
        },
    },
    "27b": {
        "early_stopping_patience": 2,
        "peft": {
            "lora_alpha": 32,
            "lora_dropout": 0.1,
            "r": 32,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "training": {
            "num_train_epochs": 2,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "optim": "adamw_torch_fused",
            "eval_strategy": "steps",
            "eval_steps": 50,
            "save_strategy": "steps",
            "save_steps": 50,
            "logging_steps": 50,
            "learning_rate": 1e-5,
            "weight_decay": 0.1,
            "fp16": False,
            "bf16": True,
            "max_grad_norm": 0.3,
            "warmup_ratio": 0.06,
            "lr_scheduler_type": "cosine",
        },
    },
    "31b": {
        "early_stopping_patience": 2,
        "peft": {
            "lora_alpha": 64,
            "lora_dropout": 0.1,
            "r": 32,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "optim": "adamw_torch_fused",
            "eval_strategy": "steps",
            "eval_steps": 100,
            "save_strategy": "steps",
            "save_steps": 100,
            "logging_steps": 50,
            "learning_rate": 1e-5,
            "weight_decay": 0.1,
            "fp16": False,
            "bf16": True,
            "max_grad_norm": 0.3,
            "warmup_ratio": 0.06,
            "lr_scheduler_type": "cosine",
        },
    },
    "32b": {
        "early_stopping_patience": 2,
        "peft": {
            "lora_alpha": 32,
            "lora_dropout": 0.15,
            "r": 16,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "training": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "optim": "adamw_torch_fused",
            "eval_strategy": "steps",
            "eval_steps": 100,
            "save_strategy": "steps",
            "save_steps": 100,
            "logging_steps": 50,
            "learning_rate": 1e-5,
            "weight_decay": 0.1,
            "fp16": False,
            "bf16": True,
            "max_grad_norm": 0.3,
            "warmup_ratio": 0.06,
            "lr_scheduler_type": "cosine",
        },
    },
}

if USE_UNSLOTH:
    for params in LLM_TRAINING_PARAMS.values():
        if "peft" in params and "lora_dropout" in params["peft"]:
            params["peft"]["lora_dropout"] = 0

# --- Phase 1 oracle linking ---
# Training only: inject gold QIDs/PIDs into prompts. Leave True for Phase 1/2.
# Eval ignores this — use --oracle / --oracle-links in validate_vllm.py.
USE_ORACLE_LINKS = True

# Also train on paraphrased_question as data augmentation
USE_PARAPHRASE_AUGMENTATION = False

# --- SPARQL Executor ---
# "qlever" = self-hosted QLever (primary, reproducible)
# "wdqs"   = live public Wikidata Query Service (smoke tests / fallback)
SPARQL_EXECUTOR = os.environ.get("SPARQL_EXECUTOR", "qlever")
SPARQL_ENDPOINTS = {
    "qlever": os.environ.get("QLEVER_ENDPOINT", "http://localhost:7019"),
    "wdqs": os.environ.get("WDQS_ENDPOINT", "https://query.wikidata.org/sparql"),
}
SPARQL_TIMEOUT_SECONDS = 60
SPARQL_USER_AGENT = "FinetuneKGQA/0.1 (LC-QuAD evaluation; research)"

# --- RAG Parameters ---
# Separate top-k for property vs entity corpora (Phase 2 retrieval).
RAG_PARAMS = {
    "initial_k": 50,
    "top_k_properties": 12,
    "top_k_entities": 12,
    # Combined budget injected into the prompt (oracle + retrieved)
    "top_k": 24,
}

RERANKER_MAX_LENGTH = 2048

MRL_PARAMS = {
    "truncate_dim": None,
}

# Phase 1: skip FAISS and use gold-oracle (or rerank-all properties only).
# Phase 2: set False after embedding + FAISS indexes are built.
BYPASS_EMBEDDING_ONLY = True
