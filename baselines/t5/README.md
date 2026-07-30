# T5 SPARQL Query-Building Baseline (Banerjee et al., SIGIR 2022)

Parallel path next to the main Qwen RAG pipeline. Gold entities/relations are
assumed given; the model only builds SPARQL (query building).

**Status:** untested — prepare/train/eval have not been run on this
codebase yet.

Paper: [Modern Baselines for SPARQL Semantic Parsing](https://doi.org/10.1145/3477495.3531841)  
Code reference: https://github.com/debayan/sigir2022-sparqlbaselines

The main project is causal-LM + Unsloth + vLLM. T5 needs encoder–decoder training,
sentinel tokenisation of Wikidata prefixes, and a plain `generate()` loop — not a
config flip on `MODELS["llm"]`.

## Layout

| File | Role |
|------|------|
| `sentinel_codec.py` | Map SPARQL keywords / `wd:`… prefixes ↔ `<extra_id_N>` |
| `prepare_data.py` | LC-QuAD `*_with_links.json` → `train.jsonl` / `test.jsonl` |
| `train.py` | HuggingFace `Seq2SeqTrainer` (t5-small / t5-base) |
| `eval.py` | Beam search → decode → QLever/WDQS answer-set accuracy |
| `test_codec.py` | Codec round-trip smoke tests |

## Prerequisites

1. Download LC-QuAD with gold links (shared with main pipeline):

```bash
python run_project.py 1
```

2. Optional: build Wikidata chunks so entity/relation **labels** enrich the
   Banerjee-style input (falls back to `null` labels if missing):

```bash
python run_project.py 2
```

3. Working SPARQL endpoint for eval (`config.SPARQL_EXECUTOR`, usually QLever).

No Unsloth / vLLM needed — plain `transformers` + `datasets` + `torch`.

## Run

```bash
# Codec self-check
python -m baselines.t5.test_codec

# Encode data → data/t5_baseline/{train,test}.jsonl
python -m baselines.t5.prepare_data

# Fine-tune (GPU recommended; t5-small is small)
python -m baselines.t5.train --model t5-small --epochs 5 --bf16

# Evaluate (beam=10, first non-empty matching answer set)
python -m baselines.t5.eval --model-dir data/t5-small-sparql-qb
```

Or via the control panel: options **30** (prepare), **31** (train), **32** (eval).

## Input / output format

**Input** (gold E/R shuffled into the question):

```text
<question> <extra_id_DEF> <extra_id_wd:> q76 barack obama <extra_id_DEF> <extra_id_wdt:> p31 instance of
```

**Target**: SPARQL with keywords/prefixes as sentinels; IDs stay as `q76` / `p31`.

**Decode**: sentinels → tokens → glue prefixes (`wd: Q76` → `wd:Q76`) → execute.

## Scope vs main pipeline

| | This baseline | Main Qwen path |
|--|---------------|----------------|
| Task | Query building only | Full NLQ→SPARQL (+ RAG) |
| Links | Gold QIDs/PIDs | Oracle train / retrieved eval |
| Model | T5-small/base | Qwen3.6-27B LoRA |
| Serving | `model.generate` | vLLM |

Use this as a strong, cheap **QB ceiling** with gold links — not a drop-in
replacement for Phase-2 retrieval.
