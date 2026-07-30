"""
Prepare Banerjee-style T5 input/target pairs from LC-QuAD ``*_with_links.json``.

Usage:
  python -m baselines.t5.prepare_data
  python -m baselines.t5.prepare_data --max-samples 500
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Project root on sys.path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from baselines.t5.sentinel_codec import (
    SentinelVocab,
    build_input_text,
    encode_sparql_target,
)


def _load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _chunk_label_index(chunks_path: Path | None) -> dict[str, str]:
    """Build QID/PID → label from wikidata_chunks / property+entity chunk files."""
    labels: dict[str, str] = {}
    candidates: list[Path] = []
    if chunks_path and chunks_path.exists():
        candidates.append(chunks_path)
    for key in ("chunks_file", "property_chunks", "entity_chunks"):
        p = Path(config.PATHS.get(key, ""))
        if p.exists() and p not in candidates:
            candidates.append(p)

    for path in candidates:
        try:
            data = _load_json(path)
        except Exception as exc:
            print(f"  WARNING: could not read {path}: {exc}")
            continue
        if not isinstance(data, list):
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            # Common shapes from create_wikidata_chunks.py
            pid = row.get("pid") or row.get("id") or row.get("qid")
            label = row.get("label") or row.get("title") or ""
            if not pid:
                # Try parse from text header: "/* Property: P31 | instance of"
                text = row.get("text") or row.get("chunk") or ""
                m = re.search(r"\b([QP]\d+)\b", text)
                if m:
                    pid = m.group(1)
                m2 = re.search(r"\|\s*([^|*/]+)", text)
                if m2 and not label:
                    label = m2.group(1).strip()
            if pid and label:
                labels[str(pid).upper()] = str(label).strip()
    return labels


def _labels_for_ids(ids: list[str], label_map: dict[str, str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for i in ids:
        key = str(i).upper()
        out.append((key, label_map.get(key, "null")))
    return out


def convert_sample(
    sample: dict[str, Any],
    vocab: SentinelVocab,
    label_map: dict[str, str],
    shuffle: bool,
    seed: int | None,
) -> dict[str, str] | None:
    question = (sample.get("question") or "").strip()
    sparql = (sample.get("sparql") or sample.get("sparql_wikidata") or "").strip()
    if not question or not sparql:
        return None

    entities = sample.get("gold_entities") or []
    properties = sample.get("gold_properties") or []
    ent_pairs = _labels_for_ids(entities, label_map)
    rel_pairs = _labels_for_ids(properties, label_map)

    inp = build_input_text(
        question,
        ent_pairs,
        rel_pairs,
        vocab=vocab,
        shuffle=shuffle,
        seed=seed,
    )
    tgt = encode_sparql_target(sparql, vocab=vocab)
    return {
        "question": question,
        "input": inp,
        "target": tgt,
        "gold_sparql": sparql,
        "gold_entities": entities,
        "gold_properties": properties,
    }


def prepare_split(
    src: Path,
    dst: Path,
    vocab: SentinelVocab,
    label_map: dict[str, str],
    shuffle: bool,
    seed: int,
    max_samples: int | None = None,
) -> int:
    rows = _load_json(src)
    if max_samples is not None:
        rows = rows[:max_samples]

    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dst, "w", encoding="utf-8") as f:
        for i, sample in enumerate(rows):
            converted = convert_sample(
                sample,
                vocab=vocab,
                label_map=label_map,
                shuffle=shuffle,
                seed=seed + i if shuffle else None,
            )
            if converted is None:
                continue
            f.write(json.dumps(converted, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare T5 SPARQL baseline data")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=config.PATHS["t5_baseline_data"],
        help="Output directory for train/test jsonl",
    )
    parser.add_argument("--no-shuffle", action="store_true", help="Do not shuffle E/R")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--chunks",
        type=str,
        default=None,
        help="Optional chunks JSON for QID/PID labels",
    )
    args = parser.parse_args(argv)

    train_src = Path(config.PATHS["lcquad_train_with_links"])
    test_src = Path(config.PATHS["lcquad_test_with_links"])
    if not train_src.exists() or not test_src.exists():
        raise SystemExit(
            f"Missing LC-QuAD with_links files.\n"
            f"  Expected: {train_src}\n"
            f"            {test_src}\n"
            f"Run: python run_project.py 1"
        )

    out_dir = Path(args.out_dir)
    vocab = SentinelVocab.from_vocab()
    label_map = _chunk_label_index(Path(args.chunks) if args.chunks else None)
    print(f"Label map size: {len(label_map)}")

    # Persist vocab for train/eval reproducibility
    vocab_path = out_dir / "vocab.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {"token_to_sentinel": vocab.token_to_sentinel},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Wrote vocab -> {vocab_path}")

    shuffle = not args.no_shuffle
    n_train = prepare_split(
        train_src,
        out_dir / "train.jsonl",
        vocab,
        label_map,
        shuffle=shuffle,
        seed=args.seed,
        max_samples=args.max_samples,
    )
    n_test = prepare_split(
        test_src,
        out_dir / "test.jsonl",
        vocab,
        label_map,
        shuffle=False,  # stable eval inputs
        seed=args.seed,
        max_samples=args.max_samples,
    )
    print(f"Wrote {n_train} train -> {out_dir / 'train.jsonl'}")
    print(f"Wrote {n_test} test  -> {out_dir / 'test.jsonl'}")


if __name__ == "__main__":
    main()
