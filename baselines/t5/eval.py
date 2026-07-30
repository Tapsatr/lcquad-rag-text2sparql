"""
Evaluate a fine-tuned T5 SPARQL model with beam search + SPARQL execution.

Mirrors Banerjee et al.: take top-k beams, execute in rank order, first non-empty
query whose answer set matches gold counts as a hit.

Usage:
  python -m baselines.t5.eval --model-dir data/t5-small-sparql-qb
  python -m baselines.t5.eval --model-dir data/t5-small-sparql-qb --max-samples 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from baselines.t5.sentinel_codec import SentinelVocab, decode_to_sparql
from src.utils.wikidata_executor import (
    WikidataExecutor,
    answers_equal,
    is_empty_result,
)


def _load_jsonl(path: Path, max_samples: int | None = None) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def _load_vocab(data_dir: Path) -> SentinelVocab:
    vocab_path = data_dir / "vocab.json"
    if vocab_path.exists():
        with open(vocab_path, encoding="utf-8") as f:
            data = json.load(f)
        t2s = data["token_to_sentinel"]
        s2t = {v: k for k, v in t2s.items()}
        return SentinelVocab(t2s, s2t)
    return SentinelVocab.from_vocab()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate T5 SPARQL baseline")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Directory with fine-tuned T5 + tokenizer "
        f"(default: {config.PATHS['t5_baseline_model']})",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=config.PATHS["t5_baseline_data"],
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Results JSON path (default: PATHS['t5_baseline_results']/eval.json)",
    )
    parser.add_argument(
        "--skip-execute",
        action="store_true",
        help="Only generate SPARQL; skip KG execution",
    )
    args = parser.parse_args(argv)
    if not args.model_dir:
        args.model_dir = config.PATHS["t5_baseline_model"]
    if not Path(args.model_dir).exists():
        raise SystemExit(
            f"Missing model dir {args.model_dir}. "
            f"Train first: python -m baselines.t5.train"
        )

    data_dir = Path(args.data_dir)
    test_path = data_dir / f"{args.split}.jsonl"
    if not test_path.exists():
        raise SystemExit(f"Missing {test_path}. Run prepare_data first.")

    rows = _load_jsonl(test_path, args.max_samples)
    vocab = _load_vocab(data_dir)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(device)
    model.eval()

    executor = None if args.skip_execute else WikidataExecutor()

    out_path = Path(
        args.out
        or os.path.join(config.PATHS["t5_baseline_results"], "eval.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hits = 0
    scored = 0
    skipped_empty_gold = 0
    results: list[dict] = []

    def generate_batch(inputs: list[str]) -> list[list[str]]:
        enc = tokenizer(
            inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        with torch.no_grad():
            outs = model.generate(
                **enc,
                num_beams=args.beam_size,
                num_return_sequences=args.beam_size,
                max_new_tokens=args.max_new_tokens,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(outs, skip_special_tokens=False)
        # Group by example
        grouped: list[list[str]] = []
        for i in range(0, len(decoded), args.beam_size):
            beams = [decode_to_sparql(d, vocab) for d in decoded[i : i + args.beam_size]]
            grouped.append(beams)
        return grouped

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        beam_groups = generate_batch([r["input"] for r in batch])

        for row, beams in zip(batch, beam_groups):
            gold = row.get("gold_sparql") or ""
            record: dict = {
                "question": row.get("question"),
                "gold_sparql": gold,
                "beams": beams,
                "match": False,
                "match_rank": None,
                "chosen_sparql": None,
                "status": None,
            }

            if args.skip_execute:
                record["status"] = "generated_only"
                results.append(record)
                continue

            assert executor is not None
            gold_status, gold_res = executor.execute(gold)
            if gold_status != "success" or is_empty_result(gold_res):
                skipped_empty_gold += 1
                record["status"] = "skip_empty_gold"
                results.append(record)
                continue

            scored += 1
            matched = False
            first_nonempty = None
            for rank, pred in enumerate(beams, start=1):
                status, pred_res = executor.execute(pred)
                if status != "success" or is_empty_result(pred_res):
                    continue
                if first_nonempty is None:
                    first_nonempty = pred
                if answers_equal(pred_res, gold_res):
                    hits += 1
                    matched = True
                    record["match"] = True
                    record["match_rank"] = rank
                    record["chosen_sparql"] = pred
                    record["status"] = "match"
                    break

            if not matched:
                record["status"] = "no_match"
                record["chosen_sparql"] = first_nonempty or (beams[0] if beams else None)

            results.append(record)

        done = start + len(batch)
        if scored:
            print(
                f"[{done}/{len(rows)}] acc={100 * hits / scored:.2f}% "
                f"({hits}/{scored}, skipped_empty_gold={skipped_empty_gold})"
            )
        else:
            print(f"[{done}/{len(rows)}] scored=0 so far")

    summary = {
        "model_dir": args.model_dir,
        "split": args.split,
        "n_examples": len(rows),
        "scored": scored,
        "hits": hits,
        "accuracy": (hits / scored) if scored else 0.0,
        "skipped_empty_gold": skipped_empty_gold,
        "beam_size": args.beam_size,
    }
    payload = {"summary": summary, "results": results}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n=== T5 baseline eval ===")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
