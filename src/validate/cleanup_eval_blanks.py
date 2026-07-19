"""Remove evaluation CSV rows with blank Predicted_SPARQL so eval can resume."""

import argparse
import csv
import os
import sys
import tempfile

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

import config

# New name first; keep Predicted_SQL for older eval CSVs from the BIRD-shaped header.
_PRED_COLS = ("Predicted_SPARQL", "Predicted_SQL")


def _is_blank(value):
    return value is None or str(value).strip() == ""


def _pred_col(fieldnames):
    names = set(fieldnames or [])
    for col in _PRED_COLS:
        if col in names:
            return col
    return None


def cleanup_blank_rows(csv_path, *, dry_run=False):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    meta_line = None
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        first = f.readline()
        if first.startswith("# META:"):
            meta_line = first.rstrip("\n")
        else:
            f.seek(0)
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        pred_col = _pred_col(fieldnames)
        if not pred_col:
            raise ValueError(
                f"Missing Predicted_SPARQL (or legacy Predicted_SQL) column in {csv_path}"
            )
        rows = list(reader)

    kept, removed = [], []
    for row in rows:
        (removed if _is_blank(row.get(pred_col)) else kept).append(row)

    print(f"File: {csv_path}")
    print(f"  Predicted column: {pred_col}")
    print(f"  Total: {len(rows)}  Blank: {len(removed)}  Kept: {len(kept)}")
    if dry_run:
        print("Dry run — no changes.")
        return len(removed)

    if removed:
        directory = os.path.dirname(csv_path) or "."
        fd, temp_path = tempfile.mkstemp(prefix=".cleanup_eval_", suffix=".csv", dir=directory)
        os.close(fd)
        try:
            with open(temp_path, "w", encoding="utf-8", newline="") as f:
                if meta_line:
                    f.write(meta_line + "\n")
                writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
                writer.writerows(kept)
            os.replace(temp_path, csv_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
        print(f"Wrote {len(kept)} rows back.")
    else:
        print("No changes needed.")
    return len(removed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.csv:
        path = args.csv
    elif args.oracle:
        path = config.PATHS["evaluation_csv_oracle"]
    else:
        path = config.PATHS["evaluation_csv"]
    cleanup_blank_rows(path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
