"""Error breakdown for LC-QuAD evaluation CSVs."""

import argparse
import csv
import os

import config


def resolve_file_path(file_path):
    if not file_path:
        return None
    if os.path.isabs(file_path) and os.path.exists(file_path):
        return file_path
    basename = os.path.basename(file_path)
    for candidate in (
        os.path.join(config.DATA_DIR, basename),
        os.path.join(config.PROJECT_ROOT, basename),
        file_path,
    ):
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return file_path


def analyze_errors():
    parser = argparse.ArgumentParser(description="Analyze LC-QuAD eval errors.")
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    filename = args.file
    if filename is None:
        try:
            user = input("Results file (Enter for evaluation_results.csv): ").strip()
            filename = user if user else "evaluation_results.csv"
        except EOFError:
            filename = "evaluation_results.csv"

    path = resolve_file_path(filename)
    if not path or not os.path.exists(path):
        print(f"Error: could not find '{filename}'.")
        return

    total = match = mismatch = exec_error = gold_error = 0
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
        if not first.startswith("# META:"):
            f.seek(0)
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if args.limit is not None and i >= args.limit:
                break
            total += 1
            status = row.get("Status", "")
            if status == "Match":
                match += 1
            elif status == "Mismatch":
                mismatch += 1
            elif status.startswith("Gold Exec Error"):
                gold_error += 1
            elif "Error" in status or "error" in status.lower():
                exec_error += 1
            else:
                exec_error += 1

    print("\n" + "=" * 50)
    print("ERROR BREAKDOWN")
    print(f"File: {path}")
    print("=" * 50)
    if total == 0:
        print("Empty file.")
        return
    print(f"Total: {total}")
    print(f"Match:              {match} ({match/total*100:.2f}%)")
    print(f"Mismatch:           {mismatch} ({mismatch/total*100:.2f}%)")
    print(f"Execution Errors:   {exec_error} ({exec_error/total*100:.2f}%)")
    print(f"Gold Exec Errors:   {gold_error} ({gold_error/total*100:.2f}%)")
    print("=" * 50)


if __name__ == "__main__":
    analyze_errors()
