import os
import sys

################################################################################
# Master Runner — LC-QuAD 2.0 SPARQL / Wikidata KGQA Pipeline
################################################################################


def show_menu():
    print("\n" + "=" * 50)
    print("     LC-QuAD 2.0 SPARQL — CONTROL PANEL")
    print("=" * 50)

    print("\n--- [ PHASE 1: DATA PREPARATION ] ---")
    print("  1. Download LC-QuAD 2.0 + parse gold QIDs/PIDs")
    print("  2. Create Wikidata property/entity chunks")

    print("\n--- [ PHASE 2: RETRIEVAL MODEL TRAINING ] ---")
    print("  5. Fine-Tune Embedding Model (Phase 2 retrieval)")
    print("  6. Fine-Tune Reranker Model")

    print("\n--- [ PHASE 3: RAG INDEXING ] ---")
    print("  7. Build FAISS Index (Phase 2; properties + entities)")

    print("\n--- [ PHASE 4: RAG LLM TRAINING ] ---")
    print("  8. Fine-Tune Main RAG LLM (finetune_rag.py)")

    print("\n--- [ PHASE 5: EVALUATION ] ---")
    print(" 10. Validate via vLLM (execution accuracy)")
    print(" 13. Check Evaluation Results")
    print(" 14. Analyze Error Breakdown")
    print(" 17. Cleanup Blank Eval Rows")

    print("\n--- [ INFRA ] ---")
    print(" 20. Smoke-test SPARQL executor")

    print("\n--- [ BASELINE: T5 SPARQL QB (Banerjee et al.) ] ---")
    print(" 30. Prepare T5 sentinel data (baselines/t5/prepare_data)")
    print(" 31. Train T5-small/base (baselines/t5/train)")
    print(" 32. Eval T5 with SPARQL execution (baselines/t5/eval)")

    print("\n" + "-" * 50)
    print("  Q. Quit")
    print("=" * 50)


def execute_choice(choice, passthrough=None):
    choice_str = str(choice).strip()
    passthrough = passthrough or []
    original_argv = sys.argv
    sys.argv = [original_argv[0], *passthrough]
    try:
        return _execute_choice_impl(choice_str)
    finally:
        sys.argv = original_argv


def _execute_choice_impl(choice_str):
    try:
        if choice_str == "1":
            print("\n>>> RUNNING: download_lcquad.py...")
            from src.data_prep.download_lcquad import main as download_main
            download_main()

        elif choice_str == "2":
            print("\n>>> RUNNING: create_wikidata_chunks.py...")
            from src.data_prep.create_wikidata_chunks import main as chunks_main
            chunks_main()

        elif choice_str == "5":
            print("\n>>> RUNNING: finetune_embedding.py...")
            from src.finetune.embedding.finetune_embedding import main as finetune_embed_main
            finetune_embed_main()

        elif choice_str == "6":
            print("\n>>> RUNNING: finetune_reranker.py...")
            from src.finetune.finetune_reranker import main as finetune_rerank_main
            finetune_rerank_main()

        elif choice_str == "7":
            print("\n>>> RUNNING: build_faiss_index.py...")
            from src.finetune.embedding.build_faiss_index import main as build_index_main
            build_index_main()

        elif choice_str == "8":
            print("\n>>> RUNNING: finetune_rag.py...")
            from src.finetune.finetune_rag import main as finetune_rag_main
            finetune_rag_main()

        elif choice_str == "10":
            print("\n>>> RUNNING: validate_vllm.py...")
            from src.validate.validate_vllm import main as validate_vllm_main
            validate_vllm_main()

        elif choice_str == "13":
            print("\n>>> RUNNING: check_results.py...")
            from src.validate.check_results import main as check_results_main
            check_results_main()

        elif choice_str == "14":
            print("\n>>> RUNNING: analyze_results_errors.py...")
            from src.validate.analyze_results_errors import analyze_errors
            analyze_errors()

        elif choice_str == "17":
            print("\n>>> RUNNING: cleanup_eval_blanks.py...")
            from src.validate.cleanup_eval_blanks import main as cleanup_main
            cleanup_main()

        elif choice_str == "20":
            print("\n>>> RUNNING: smoke_test_executor.py...")
            import runpy
            import os as _os
            smoke_path = _os.path.join(
                _os.path.dirname(_os.path.abspath(__file__)),
                "scripts",
                "smoke_test_executor.py",
            )
            runpy.run_path(smoke_path, run_name="__main__")

        elif choice_str == "30":
            print("\n>>> RUNNING: baselines.t5.prepare_data...")
            from baselines.t5.prepare_data import main as t5_prepare_main
            t5_prepare_main()

        elif choice_str == "31":
            print("\n>>> RUNNING: baselines.t5.train...")
            from baselines.t5.train import main as t5_train_main
            t5_train_main()

        elif choice_str == "32":
            print("\n>>> RUNNING: baselines.t5.eval...")
            from baselines.t5.eval import main as t5_eval_main
            t5_eval_main()

        else:
            print(f"\nInvalid choice: '{choice_str}'.")
            return False

        print("\nScript finished successfully.")
        return True

    except ImportError as e:
        print(f"\nIMPORT ERROR: {e}")
        return False
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        return False


def _extract_choice_and_passthrough():
    choice = os.environ.get("RUN_OPTION")
    passthrough = []
    args = sys.argv[1:]

    if not choice and args:
        choice = args.pop(0)

    if "--" in args:
        passthrough = args[args.index("--") + 1 :]
    elif args:
        passthrough = args

    return choice, passthrough


def main():
    choice, passthrough = _extract_choice_and_passthrough()

    if choice:
        choice_str = choice.strip().lower()
        if choice_str == "q":
            print("Exiting control panel.")
            sys.exit(0)

        print(f"Container Mode: Running option '{choice}' non-interactively...")
        success = execute_choice(choice, passthrough)
        sys.exit(0 if success else 1)

    while True:
        show_menu()
        try:
            choice = input("Enter the number of the script to run: ")
            choice_str = choice.strip().lower()
            if choice_str == "q":
                print("Exiting control panel.")
                break
            execute_choice(choice)
            print("\nReturning to main menu.")
        except EOFError:
            print("\nStandard input closed. Exiting.")
            break
        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting.")
            break


if __name__ == "__main__":
    main()
