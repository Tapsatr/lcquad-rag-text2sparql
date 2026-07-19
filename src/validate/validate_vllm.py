################################################################################
# LC-QuAD 2.0 evaluation via vLLM — SPARQL execution accuracy.
#
# Compares predicted vs gold answer sets by executing both SPARQL queries
# against the same Wikidata endpoint (QLever primary / WDQS fallback).
################################################################################

import os
import sys
import json
import time
import csv
import traceback
from datetime import datetime
from pathlib import Path

import faiss
from openai import OpenAI
import concurrent.futures

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.utils.rag_manager import RAGManager
from src.utils.model_handlers import get_model_handler
from src.utils.vllm_lifecycle import stop_vllm_on_exit_if
from src.utils.wikidata_executor import WikidataExecutor, answers_equal, answer_prf, is_empty_result

model_handler = get_model_handler(config.MODELS["llm"])

merged_model_path = Path(config.PATHS["merged_model"])
rag_components_path = Path(config.PATHS["rag_components_specialist"])
reranker_model_name = config.MODELS["reranker"]
validation_file = Path(config.PATHS["validation_file"])

TOP_K_PROPS = config.RAG_PARAMS["top_k_properties"]
TOP_K_ENTS = config.RAG_PARAMS["top_k_entities"]

NUM_EVAL_EXAMPLES = None
NUM_VOTES = 10
TEMPERATURE = 0.6
PARALLEL_QUESTIONS = 5  # lower default: SPARQL endpoint rate limits
ENABLE_RETRY = True
MAX_OUTPUT_TOKENS = 6000
API_MAX_RETRIES = 2
API_REQUEST_TIMEOUT = 600.0

ORACLE_MODE = False  # gold QIDs/PIDs only (Phase 1 ceiling)
# Eval defaults off — do not inherit config.USE_ORACLE_LINKS (training default).
# Opt in with --oracle / --oracle-links; --no-oracle-links forces False.
USE_ORACLE_LINKS = False


class VLLMApiError(Exception):
    pass


def _parse_arguments():
    global NUM_VOTES, TEMPERATURE, ENABLE_RETRY, ORACLE_MODE, PARALLEL_QUESTIONS, USE_ORACLE_LINKS

    import argparse

    parser = argparse.ArgumentParser(description="Evaluate LC-QuAD SPARQL model via vLLM.")
    parser.add_argument("--num-votes", type=int, default=NUM_VOTES)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--parallel-questions", type=int, default=PARALLEL_QUESTIONS)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--oracle", action="store_true", help="Use gold QIDs/PIDs only.")
    parser.add_argument("--no-oracle-links", action="store_true")
    parser.add_argument("--oracle-links", action="store_true")
    parser.add_argument("--stop-vllm-on-exit", action="store_true")
    parser.add_argument("--executor", choices=["qlever", "wdqs"], default=None)
    args = parser.parse_args()

    NUM_VOTES = args.num_votes
    TEMPERATURE = args.temperature
    ENABLE_RETRY = not args.no_retry
    ORACLE_MODE = args.oracle
    PARALLEL_QUESTIONS = args.parallel_questions

    if args.no_oracle_links:
        USE_ORACLE_LINKS = False
    elif args.oracle_links or args.oracle:
        USE_ORACLE_LINKS = True

    if TEMPERATURE == 0.0:
        NUM_VOTES = 1

    if args.executor:
        config.SPARQL_EXECUTOR = args.executor

    stop_vllm_on_exit = args.stop_vllm_on_exit or os.getenv(
        "STOP_VLLM_ON_EXIT", ""
    ).strip().lower() in ("1", "true", "yes")

    print("Configuration:")
    print(f"  Votes: {NUM_VOTES}")
    print(f"  Temperature: {TEMPERATURE}")
    print(f"  Parallel: {PARALLEL_QUESTIONS}")
    print(f"  Retry: {ENABLE_RETRY}")
    print(f"  Oracle mode: {ORACLE_MODE}")
    print(f"  Oracle links: {USE_ORACLE_LINKS}")
    print(f"  Executor: {config.SPARQL_EXECUTOR}")
    return stop_vllm_on_exit


def load_schema_chunks(components_path):
    print(f"--- Loading chunks from: {components_path} ---")
    path = os.path.join(components_path, "schema_chunks.json")
    if not os.path.exists(path):
        path = config.PATHS["chunks_file"]
    with open(path, "r", encoding="utf-8") as f:
        schema_chunks = json.load(f)
    print(f"Loaded {len(schema_chunks)} chunks.")
    return schema_chunks


def build_chunk_map(schema_chunks):
    m = {}
    for c in schema_chunks:
        cid = c.get("chunk_id") or c.get("table_name")
        if cid:
            m[cid] = c
    return m


def retrieve_context(question, item, schema_chunks, chunk_map, rag_manager):
    """Build knowledge context via oracle links and/or retrieval."""
    chunks = []
    seen = set()

    gold_props = item.get("gold_properties") or []
    gold_ents = item.get("gold_entities") or []

    if ORACLE_MODE or USE_ORACLE_LINKS:
        for cid in list(gold_props) + list(gold_ents):
            c = chunk_map.get(cid)
            if c and c["content"] not in seen:
                chunks.append(c)
                seen.add(c["content"])
        if ORACLE_MODE:
            return RAGManager.reconstruct_context(chunks)

    if not config.BYPASS_EMBEDDING_ONLY and rag_manager is not None:
        props, ents = rag_manager.retrieve_for_question(
            question, top_k_properties=TOP_K_PROPS, top_k_entities=TOP_K_ENTS
        )
        for c in props + ents:
            if len(chunks) >= config.RAG_PARAMS["top_k"]:
                break
            if c["content"] not in seen:
                chunks.append(c)
                seen.add(c["content"])

    if not chunks and (gold_props or gold_ents) and (ORACLE_MODE or USE_ORACLE_LINKS):
        # Fallback textual stub when chunk files lack metadata (oracle paths only)
        return (
            f"Entities: {', '.join(gold_ents)}\n"
            f"Properties: {', '.join(gold_props)}"
        )
    return RAGManager.reconstruct_context(chunks)


def create_prompt_string(question, context, previous_sparql=None, error_msg=None):
    user_prompt = f"""You are an expert Wikidata SPARQL programmer. Write a SPARQL query that answers the question using ONLY the entities and properties listed in the knowledge context below.

Provide your step-by-step reasoning inside <think></think> tags before writing the final SPARQL.

Knowledge context:
```
{context}
```

Question:
{question}"""

    if previous_sparql and error_msg:
        user_prompt += (
            f"\n\nYour previous SPARQL query:\n```sparql\n{previous_sparql}\n```\n"
            f"Failed with the following error:\n{error_msg}\n"
            f"Please fix the error and provide a corrected SPARQL query."
        )
    return user_prompt


def generate_responses_openai(client, model_name, user_prompt, temp_override=None):
    current_temp = temp_override if temp_override is not None else TEMPERATURE
    for attempt in range(API_MAX_RETRIES + 1):
        try:
            chat_response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": user_prompt}],
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=current_temp,
                top_p=0.95,
                n=NUM_VOTES,
                stream=True,
                extra_body={"top_k": 20},
            )
            responses = [""] * NUM_VOTES
            for chunk in chat_response:
                for choice in chunk.choices:
                    if choice.delta.content:
                        responses[choice.index] += choice.delta.content
            return responses
        except Exception as e:
            if attempt < API_MAX_RETRIES:
                time.sleep(2 ** attempt)
            else:
                raise VLLMApiError(str(e)) from e


def normalize_sparql(sparql):
    if not isinstance(sparql, str):
        return ""
    sparql = sparql.strip()
    if sparql.endswith(";"):
        sparql = sparql[:-1]
    return sparql


def clean_and_extract_sparql(raw_response):
    return model_handler.extract_sparql(raw_response)


def get_best_voted_sparql_v2(
    question, client, model_name, context, predicted_raw_list, executor
):
    """Voting + retry with clean grouping via normalize_results."""
    from src.utils.wikidata_executor import normalize_results

    max_retries = 3 if ENABLE_RETRY else 1
    current_raw_list = predicted_raw_list

    for current_retry in range(max_retries):
        executed = {}
        successful = []
        for raw in current_raw_list:
            candidate = normalize_sparql(clean_and_extract_sparql(raw))
            if candidate not in executed:
                status, results = executor.execute(candidate)
                executed[candidate] = (status, results)
            status, results = executed[candidate]
            if status == "success":
                successful.append({"sparql": candidate, "raw_result": results, "status": status})

        if successful:
            groups = {}
            for c in successful:
                norm = normalize_results(c["raw_result"])
                if isinstance(norm, bool):
                    group_key = ("bool", norm)
                else:
                    group_key = ("set", frozenset(norm) if not isinstance(norm, frozenset) else norm)
                if group_key not in groups:
                    groups[group_key] = {
                        "count": 0,
                        "weight": 0.0,
                        "sparql": c["sparql"],
                        "status": c["status"],
                        "raw_result": c["raw_result"],
                    }
                elif len(c["sparql"]) < len(groups[group_key]["sparql"]):
                    groups[group_key]["sparql"] = c["sparql"]
                groups[group_key]["count"] += 1
                empty = (not isinstance(norm, bool)) and len(norm) == 0
                groups[group_key]["weight"] += 0.5 if empty else 1.0

            best = max(
                groups.values(),
                key=lambda x: (x["weight"], x["count"], -len(x["sparql"])),
            )
            print(
                f" PREDICTED (Vote {best['count']}/{NUM_VOTES}, "
                f"Weight {best['weight']:.1f}, Retry {current_retry}): "
                f"{best['sparql'][:140]}"
            )
            return best["sparql"], best["status"], best["raw_result"]

        first = normalize_sparql(clean_and_extract_sparql(current_raw_list[0]))
        exec_status, predicted_results = executor.execute(first)
        if current_retry + 1 >= max_retries:
            print(f" PREDICTED (All failed, max retries): {first[:140]}")
            return first, exec_status, predicted_results

        print(f" PREDICTED (All failed). Retrying {current_retry + 1} with: {exec_status}")
        retry_temp = 0.2 + ((current_retry + 1) * 0.2) if TEMPERATURE == 0.0 else TEMPERATURE
        prompt = create_prompt_string(question, context, first, exec_status)
        current_raw_list = generate_responses_openai(
            client, model_name, prompt, temp_override=retry_temp
        )


def evaluate_one_question(item, current_case, client, model_name, schema_chunks, chunk_map, rag_manager, executor):
    question = item["question"]
    expected_sparql = normalize_sparql(item.get("sparql") or item.get("sparql_wikidata") or "")
    uid = item.get("uid", current_case)

    try:
        context = retrieve_context(question, item, schema_chunks, chunk_map, rag_manager)
        prompt = create_prompt_string(question, context)
        responses = generate_responses_openai(client, model_name, prompt)

        pred_sparql, exec_status, predicted_results = get_best_voted_sparql_v2(
            question, client, model_name, context, responses, executor
        )

        # Establish gold ground truth on the SAME endpoint (drift neutralization).
        # Items whose gold errors or returns an empty set are un-scorable on this
        # endpoint (Wikidata drift / statements absent from, e.g., a truthy-only
        # index). Exclude them so an empty prediction cannot falsely "match" an
        # empty gold and inflate accuracy.
        gold_status, gold_results = executor.execute(expected_sparql)

        is_excluded = False
        # F1 fields default to N/A for excluded rows (kept out of F1 aggregates).
        prf = None
        if gold_status != "success":
            final_status, is_correct_bool, is_correct_str = (
                f"Excluded (Gold Exec Error: {gold_status})",
                False,
                "N/A",
            )
            is_excluded = True
        elif is_empty_result(gold_results):
            final_status, is_correct_bool, is_correct_str = (
                "Excluded (Gold Empty)",
                False,
                "N/A",
            )
            is_excluded = True
        elif exec_status == "success" and answers_equal(predicted_results, gold_results):
            final_status, is_correct_bool, is_correct_str = "Match", True, "Yes"
            prf = answer_prf(predicted_results, gold_results)
        elif exec_status == "success":
            final_status, is_correct_bool, is_correct_str = "Mismatch", False, "No"
            prf = answer_prf(predicted_results, gold_results)
        else:
            # Execution error: prediction normalizes to empty -> P/R/F1 all 0,
            # but we still record it (scored, not excluded) against the gold set.
            final_status, is_correct_bool, is_correct_str = "Execution Error", False, "No"
            prf = answer_prf(None, gold_results)

        return {
            "case": current_case,
            "uid": uid,
            "question": question,
            "expected_sparql": expected_sparql,
            "predicted_sparql": pred_sparql,
            "status": "ok",
            "final_status": final_status,
            "is_correct_bool": is_correct_bool,
            "is_correct_str": is_correct_str,
            "is_excluded": is_excluded,
            "prf": prf,
            "exec_status": exec_status,
            "retrieved_context": context,
        }
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"Worker failed (Case {current_case}): {err}")
        traceback.print_exc()
        return {
            "case": current_case,
            "uid": uid,
            "question": question,
            "expected_sparql": expected_sparql,
            "status": "worker_error",
            "error": err,
        }


def setup_evaluation_components(rag_components_path, reranker_model_name):
    print("--- Initializing OpenAI API Client for vLLM ---")
    api_base = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    api_key = os.getenv("OPENAI_API_KEY", "EMPTY")
    model_name = os.getenv("VLLM_MODEL", config.MODELS["llm"])

    client = OpenAI(base_url=api_base, api_key=api_key, timeout=API_REQUEST_TIMEOUT)
    schema_chunks = load_schema_chunks(rag_components_path)
    chunk_map = build_chunk_map(schema_chunks)

    rag_manager = None
    if not config.BYPASS_EMBEDDING_ONLY and not ORACLE_MODE:
        truncate_dim = config.MRL_PARAMS["truncate_dim"]
        initial_k = config.RAG_PARAMS["initial_k"]
        rag_manager = RAGManager(
            config.MODELS["embedding"], reranker_model_name, truncate_dim, initial_k
        )
        faiss_indexes = {}
        for corpus, fname in (
            ("property", "property_index.faiss"),
            ("entity", "entity_index.faiss"),
        ):
            path = os.path.join(rag_components_path, fname)
            if os.path.exists(path):
                faiss_indexes[corpus] = faiss.read_index(path)
        combined = os.path.join(rag_components_path, "retriever_index.faiss")
        if faiss_indexes:
            rag_manager.setup_retriever(schema_chunks, faiss_indexes)
        elif os.path.exists(combined):
            rag_manager.setup_retriever(schema_chunks, faiss.read_index(combined))
        else:
            rag_manager.setup_retriever(schema_chunks, None)
        rag_manager._load_reranker()
    else:
        print("--- Oracle / Phase-1 mode: skipping FAISS/reranker load ---")

    executor = WikidataExecutor()
    print(f"SPARQL executor backend: {executor.backend} @ {executor.endpoint}")
    print("All components loaded.")
    return client, model_name, schema_chunks, chunk_map, rag_manager, executor


def load_previous_results(results_csv_path):
    evaluated = set()
    correct, total, excluded = 0, 0, 0
    # F1 aggregates: macro (per-question average) + micro (pooled counts).
    agg = {"f1_sum": 0.0, "micro_inter": 0, "micro_pred": 0, "micro_gold": 0}
    if os.path.exists(results_csv_path):
        with open(results_csv_path, "r", encoding="utf-8") as f:
            first = f.readline()
            if not first.startswith("# META:"):
                f.seek(0)
            reader = csv.DictReader(f)
            for row in reader:
                evaluated.add(row["Question"])
                correct_val = row.get("Correct (Yes/No)")
                # Excluded (un-scorable gold) rows are recorded but kept out of
                # the accuracy denominator.
                if correct_val == "N/A":
                    excluded += 1
                    continue
                total += 1
                if correct_val == "Yes":
                    correct += 1
                _accumulate_f1(agg, row)
    return evaluated, correct, total, excluded, agg


def _accumulate_f1(agg, row):
    """Fold one scored CSV row's F1 / counts into running aggregates."""
    agg["f1_sum"] += float(row["F1"])
    agg["micro_inter"] += int(row["N_Intersection"])
    agg["micro_pred"] += int(row["N_Pred"])
    agg["micro_gold"] += int(row["N_Gold"])


def _micro_f1(inter, pred, gold):
    p = inter / pred if pred else 0.0
    r = inter / gold if gold else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def main():
    stop_vllm_on_exit = _parse_arguments()
    with stop_vllm_on_exit_if(stop_vllm_on_exit):
        _run_evaluation()


def _run_evaluation():
    results_csv_path = Path(
        config.PATHS["evaluation_csv_oracle"] if ORACLE_MODE else config.PATHS["evaluation_csv"]
    )
    context_log_path = results_csv_path.with_suffix(".context.log")
    failures_log_path = results_csv_path.with_suffix(".failures.log")

    if not merged_model_path.is_dir():
        print(f"Error: merged model not found at '{merged_model_path}'")
        sys.exit(1)
    if not validation_file.exists():
        print(f"Error: validation file not found at '{validation_file}'")
        sys.exit(1)

    client, model_name, schema_chunks, chunk_map, rag_manager, executor = setup_evaluation_components(
        rag_components_path, reranker_model_name
    )

    with open(validation_file, "r", encoding="utf-8") as f:
        validation_data = json.load(f)
    validation_data.sort(key=lambda x: (str(x.get("uid", "")), str(x.get("question") or "")))

    if NUM_EVAL_EXAMPLES is not None:
        validation_data = validation_data[:NUM_EVAL_EXAMPLES]

    evaluated, correct, total, excluded, f1_agg = load_previous_results(results_csv_path)
    print(f"Evaluating {len(validation_data)} examples (skipping {len(evaluated)} done).")

    file_mode = "a" if evaluated else "w"
    with open(results_csv_path, file_mode, newline="", encoding="utf-8") as csvfile:
        if not evaluated:
            meta = {
                "NUM_VOTES": NUM_VOTES,
                "TEMPERATURE": TEMPERATURE,
                "ENABLE_RETRY": ENABLE_RETRY,
                "ORACLE_MODE": ORACLE_MODE,
                "USE_ORACLE_LINKS": USE_ORACLE_LINKS,
                "EXECUTOR": config.SPARQL_EXECUTOR,
            }
            csvfile.write(f"# META: {json.dumps(meta)}\n")
            writer = csv.writer(csvfile)
            writer.writerow(
                [
                    "Case #",
                    "UID",
                    "Domain",
                    "Correct (Yes/No)",
                    "Status",
                    "Question",
                    "Predicted_SPARQL",
                    "Expected_SPARQL",
                    "Execution_Result",
                    "F1",
                    "Precision",
                    "Recall",
                    "N_Pred",
                    "N_Gold",
                    "N_Intersection",
                ]
            )
        else:
            writer = csv.writer(csvfile)

        remaining = [item for item in validation_data if item["question"] not in evaluated]
        n_remaining = len(remaining)
        run_start = time.time()
        print(f"\nSTARTING EVALUATION — {n_remaining} questions")
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        completed = 0
        skipped = 0
        start_offset = len(evaluated) + 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=PARALLEL_QUESTIONS) as pool:
            futures = {
                pool.submit(
                    evaluate_one_question,
                    item,
                    start_offset + idx,
                    client,
                    model_name,
                    schema_chunks,
                    chunk_map,
                    rag_manager,
                    executor,
                ): start_offset + idx
                for idx, item in enumerate(remaining)
            }
            try:
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    completed += 1
                    prefix = f"[{completed}/{n_remaining}] [Case {result['case']}]"

                    if result["status"] == "worker_error":
                        skipped += 1
                        print(f"{prefix} | SKIPPED ({result['error']})")
                        with open(failures_log_path, "a", encoding="utf-8") as flog:
                            flog.write(
                                f"Case #{result['case']} | {result['error']}\n"
                                f"Question: {result['question']}\n{'─'*60}\n"
                            )
                        continue

                    prf = result.get("prf")
                    if prf is None:
                        f1_cell = prec_cell = rec_cell = "N/A"
                        np_cell = ng_cell = ni_cell = "N/A"
                    else:
                        f1_cell = f"{prf['f1']:.4f}"
                        prec_cell = f"{prf['precision']:.4f}"
                        rec_cell = f"{prf['recall']:.4f}"
                        np_cell = prf["n_pred"]
                        ng_cell = prf["n_gold"]
                        ni_cell = prf["n_inter"]

                    writer.writerow(
                        [
                            result["case"],
                            result.get("uid", ""),
                            "Out-of-Domain",  # LC-QuAD has no in-domain split; keep column for tooling
                            result["is_correct_str"],
                            result["final_status"],
                            result["question"],
                            result["predicted_sparql"],
                            result["expected_sparql"],
                            result["exec_status"],
                            f1_cell,
                            prec_cell,
                            rec_cell,
                            np_cell,
                            ng_cell,
                            ni_cell,
                        ]
                    )
                    csvfile.flush()

                    with open(context_log_path, "a", encoding="utf-8") as ctx:
                        ctx.write(
                            f"\n{'='*60}\nCase #{result['case']} | UID: {result.get('uid')}\n"
                            f"Question: {result['question']}\n"
                            f"Expected: {result['expected_sparql']}\n"
                            f"--- Context ---\n{result['retrieved_context']}\n"
                            f"Predicted: {result['predicted_sparql']}\n"
                            f"Result: {result['is_correct_str']} ({result['final_status']})\n"
                        )

                    if result.get("is_excluded"):
                        excluded += 1
                        print(
                            f"{prefix} | EXCLUDED ({result['final_status']}) | "
                            f"{result['question'][:70]}"
                        )
                        continue

                    total += 1
                    if result["is_correct_bool"]:
                        correct += 1

                    prf = result.get("prf")
                    if prf is not None:
                        f1_agg["f1_sum"] += prf["f1"]
                        f1_agg["micro_inter"] += prf["n_inter"]
                        f1_agg["micro_pred"] += prf["n_pred"]
                        f1_agg["micro_gold"] += prf["n_gold"]

                    icon = "MATCH" if result["final_status"] == "Match" else result["final_status"]
                    acc = (correct / total) * 100 if total else 0
                    macro_f1 = (f1_agg["f1_sum"] / total * 100) if total else 0
                    print(
                        f"{prefix} | {icon} | Acc {correct}/{total} ({acc:.2f}%) "
                        f"| macroF1 {macro_f1:.2f}% | {result['question'][:70]}"
                    )

            except KeyboardInterrupt:
                print("\nInterrupted — cancelling pending...")
                for f in futures:
                    f.cancel()

        acc = (correct / total) * 100 if total else 0
        macro_f1 = (f1_agg["f1_sum"] / total * 100) if total else 0
        micro_f1 = _micro_f1(
            f1_agg["micro_inter"], f1_agg["micro_pred"], f1_agg["micro_gold"]
        ) * 100
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        print(f"Results: {results_csv_path}")
        print(f"Total scored: {total}")
        print(f"Correct: {correct}")
        print(f"Execution Accuracy: {acc:.2f}%  (over scored items)")
        print(f"Macro-F1: {macro_f1:.2f}%  (mean per-question F1 over scored items)")
        print(f"Micro-F1: {micro_f1:.2f}%  (pooled over scored items)")
        # Progress line compatible with bird-eval style tooling (label is legacy):
        print(f"Out-of-Domain: {correct}/{total} ({acc:.2f}%)")
        if excluded:
            print(f"Excluded (gold empty/error on endpoint, not scored): {excluded}")
        if skipped:
            print(f"Skipped (will retry): {skipped} — see {failures_log_path}")
        print(f"Elapsed: {time.time() - run_start:.1f}s")
        print("=" * 50)


if __name__ == "__main__":
    main()
