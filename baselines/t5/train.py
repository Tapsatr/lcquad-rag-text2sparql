"""
Fine-tune T5 (small/base) for SPARQL query building with sentinel inputs.

Usage:
  python -m baselines.t5.train --model t5-small
  python -m baselines.t5.train --model t5-base --epochs 5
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train T5 SPARQL baseline")
    parser.add_argument("--model", type=str, default="t5-small", help="HF model id")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=config.PATHS["t5_baseline_data"],
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Checkpoint dir (default: PATHS['t5_baseline_model'] or data/<model>-sparql-qb)",
    )
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-source-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=256)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    if not train_path.exists():
        raise SystemExit(
            f"Missing {train_path}. Run: python -m baselines.t5.prepare_data"
        )

    model_tag = args.model.split("/")[-1]
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif model_tag == "t5-small":
        output_dir = Path(config.PATHS["t5_baseline_model"])
    else:
        output_dir = Path(os.path.join(config.DATA_DIR, f"{model_tag}-sparql-qb"))

    from datasets import load_dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        set_seed,
    )

    set_seed(args.seed)

    raw = load_dataset("json", data_files={"train": str(train_path)})
    split = raw["train"].train_test_split(test_size=args.eval_ratio, seed=args.seed)
    train_ds, eval_ds = split["train"], split["test"]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    # Ensure sentinel tokens are known (they are for T5; still resize if needed)
    special = [f"<extra_id_{i}>" for i in range(100)]
    tokenizer.add_special_tokens({"additional_special_tokens": special})
    model.resize_token_embeddings(len(tokenizer))

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["input"],
            max_length=args.max_source_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=args.max_target_length,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_ds.map(
        preprocess, batched=True, remove_columns=train_ds.column_names
    )
    eval_tok = eval_ds.map(
        preprocess, batched=True, remove_columns=eval_ds.column_names
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        fp16=args.fp16,
        bf16=args.bf16,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    print(f"Training {args.model} -> {output_dir}")
    print(f"  train={len(train_tok)} eval={len(eval_tok)}")
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    meta = {
        "model": args.model,
        "data_dir": str(data_dir),
        "epochs": args.epochs,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
    }
    with open(output_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved checkpoint -> {output_dir}")


if __name__ == "__main__":
    main()
