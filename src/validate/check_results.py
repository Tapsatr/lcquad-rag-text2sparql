"""Summarize LC-QuAD evaluation accuracy from CSV results."""

import argparse
import csv
import os

import config

results_csv_path = config.PATHS["evaluation_csv"]
results_oracle_csv_path = config.PATHS["evaluation_csv_oracle"]


def calculate_accuracy(file_path, limit=None):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None

    correct, total, excluded = 0, 0, 0
    # F1 aggregates: macro (per-question average) + micro (pooled counts).
    f1_sum = 0.0
    micro_inter = micro_pred = micro_gold = 0
    with open(file_path, "r", encoding="utf-8") as f:
        first = f.readline()
        if not first.startswith("# META:"):
            f.seek(0)
        reader = csv.DictReader(f)
        for row in reader:
            if limit is not None and total >= limit:
                break
            correct_val = row.get("Correct (Yes/No)")
            # Excluded (un-scorable gold) rows are recorded but kept out of the
            # accuracy denominator.
            if correct_val == "N/A":
                excluded += 1
                continue
            total += 1
            if correct_val == "Yes":
                correct += 1
            f1_sum += float(row["F1"])
            micro_inter += int(row["N_Intersection"])
            micro_pred += int(row["N_Pred"])
            micro_gold += int(row["N_Gold"])

    acc = (correct / total) * 100 if total else 0
    macro_f1 = (f1_sum / total * 100) if total else None
    micro_f1 = _micro_f1(micro_inter, micro_pred, micro_gold) * 100 if total else None
    return {
        "correct": correct,
        "total": total,
        "acc": acc,
        "excluded": excluded,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
    }


def _micro_f1(inter, pred, gold):
    p = inter / pred if pred else 0.0
    r = inter / gold if gold else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def resolve_file_path(file_path):
    if not file_path:
        return None
    if os.path.isabs(file_path) and os.path.isfile(file_path):
        return file_path

    basename = os.path.basename(file_path)
    eval_results_dir = os.path.join(config.PROJECT_ROOT, "eval_results")
    candidates = [
        os.path.join(eval_results_dir, file_path, "evaluation_results.csv"),
        os.path.join(eval_results_dir, file_path),
        os.path.join(config.DATA_DIR, basename),
        os.path.join(config.PROJECT_ROOT, basename),
        file_path,
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return file_path


def main():
    parser = argparse.ArgumentParser(description="Check LC-QuAD evaluation accuracy.")
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    filename = args.file
    if filename is None:
        try:
            user = input("Results file (Enter for evaluation_results.csv): ").strip()
            filename = user if user else None
        except EOFError:
            filename = None

    limit = args.limit
    paths = []
    if filename:
        paths.append(resolve_file_path(filename))
    else:
        paths.append(resolve_file_path(results_csv_path))
        paths.append(resolve_file_path(results_oracle_csv_path))

    for path in paths:
        print(f"\n=== Results for {path} ===")
        stats = calculate_accuracy(path, limit=limit)
        if stats:
            # LC-QuAD has no in-domain split. Print a single accuracy line.
            # Keep Out-of-Domain label for tooling compatibility with BIRD scripts.
            print(
                f"Out-of-Domain: {stats['correct']}/{stats['total']} "
                f"({stats['acc']:.2f}%)"
            )
            print(f"Execution Accuracy: {stats['acc']:.2f}%  ({stats['correct']}/{stats['total']})")
            if stats.get("macro_f1") is not None:
                print(
                    f"Macro-F1: {stats['macro_f1']:.2f}%  "
                    f"(mean per-question F1 over {stats['total']} scored)"
                )
                print(f"Micro-F1: {stats['micro_f1']:.2f}%  (pooled over scored items)")
            if stats.get("excluded"):
                print(f"Excluded (gold empty/error, not scored): {stats['excluded']}")


if __name__ == "__main__":
    main()
