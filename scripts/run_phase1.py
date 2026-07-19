#!/usr/bin/env python3
"""
Phase 1 orchestration for FinetuneKGQA.

Safe by default: --dry-run / --up-to chunks do not touch the GPU.
Use --skip-smoke for data-only (no SPARQL endpoint). Use --skip-reranker for
Phase 1 oracle MVP. Training and full eval require --i-approve-gpu.
Start ./serve_vllm.sh before --up-to eval (orchestrator does not launch it).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


STEPS = [
    ("executor_smoke", 20, "Smoke-test SPARQL executor", False),
    ("download", 1, "Download LC-QuAD + parse gold links", False),
    ("chunks", 2, "Create Wikidata chunks", False),
    ("reranker", 6, "Fine-tune reranker (optional Phase 1)", True),
    ("train", 8, "Fine-tune RAG LLM + merge", True),
    ("eval", 10, "vLLM evaluation with --oracle", True),
]

UP_TO_ORDER = ["executor_smoke", "download", "chunks", "reranker", "train", "eval"]


def run_option(option: int, passthrough=None, dry_run: bool = False):
    cmd = [sys.executable, "run_project.py", str(option)]
    if passthrough:
        cmd.append("--")
        cmd.extend(passthrough)
    print(f"\n>>> {' '.join(cmd)}")
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Phase 1 LC-QuAD pipeline orchestrator.")
    parser.add_argument(
        "--up-to",
        choices=UP_TO_ORDER,
        default="chunks",
        help="Run steps through this inclusive stage (default: chunks = safe/no GPU).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print steps only.")
    parser.add_argument(
        "--i-approve-gpu",
        action="store_true",
        help="Required to run reranker/train/eval GPU stages.",
    )
    parser.add_argument("--skip-reranker", action="store_true", help="Skip option 6.")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip executor smoke test.")
    args = parser.parse_args()

    stop_idx = UP_TO_ORDER.index(args.up_to)
    selected = UP_TO_ORDER[: stop_idx + 1]

    print("Phase 1 plan:")
    for name, option, desc, needs_gpu in STEPS:
        if name not in selected:
            continue
        if name == "reranker" and args.skip_reranker:
            continue
        if name == "executor_smoke" and args.skip_smoke:
            continue
        flag = " [GPU]" if needs_gpu else ""
        print(f"  - ({option}) {desc}{flag}")

    for name, option, desc, needs_gpu in STEPS:
        if name not in selected:
            continue
        if name == "reranker" and args.skip_reranker:
            continue
        if name == "executor_smoke" and args.skip_smoke:
            continue
        if needs_gpu and not args.i_approve_gpu and not args.dry_run:
            print(
                f"\nSTOP: step '{name}' needs GPU. Re-run with --i-approve-gpu "
                f"after explicit approval, or use --dry-run."
            )
            sys.exit(2)

        passthrough = None
        if name == "eval":
            passthrough = ["--oracle", "--num-votes", "10"]
        code = run_option(option, passthrough=passthrough, dry_run=args.dry_run)
        if code != 0:
            print(f"Step {name} failed with exit {code}")
            sys.exit(code)

    print("\nPhase 1 orchestration finished.")
    if args.up_to in ("train", "eval") and not args.dry_run:
        print("Remember: start vLLM with ./serve_vllm.sh before eval if not already running.")


if __name__ == "__main__":
    main()
