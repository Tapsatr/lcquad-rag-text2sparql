################################################################################
# Download LC-QuAD 2.0 from HuggingFace and parse gold QIDs/PIDs from SPARQL.
#
# Outputs:
#   data/lcquad/train.json
#   data/lcquad/test.json
#   data/lcquad/train_with_links.json
#   data/lcquad/test_with_links.json
################################################################################

import json
import os
import sys
from pathlib import Path

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.utils.gold_link_parser import annotate_dataset


def _row_to_dict(row) -> dict:
    """Normalize a HF dataset row to a plain JSON-serializable dict."""
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    return dict(row)


def _prefer_question(sample: dict) -> str:
    """Prefer human question; fall back to paraphrase / NNQT."""
    for key in ("question", "paraphrased_question", "NNQT_question"):
        val = sample.get(key)
        if val and str(val).strip() and str(val).strip().lower() not in ("none", "null"):
            return str(val).strip()
    return ""


def download_and_save():
    from datasets import load_dataset

    out_dir = Path(config.DATA_DIR) / "lcquad"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("--- Loading HuggingFace dataset: mohnish/lc_quad ---")
    ds = load_dataset("mohnish/lc_quad", trust_remote_code=True)

    for split_name, path_key in (
        ("train", "lcquad_train"),
        ("test", "lcquad_test"),
    ):
        if split_name not in ds:
            print(f"WARNING: split '{split_name}' not found; skipping.")
            continue

        raw = [_row_to_dict(row) for row in ds[split_name]]
        # Normalize: ensure a usable question field and sparql alias
        for sample in raw:
            q = _prefer_question(sample)
            if q:
                sample["question"] = q
            sparql = (sample.get("sparql_wikidata") or "").strip()
            sample["sparql"] = sparql

        # Drop rows with empty SPARQL or empty question
        filtered = [
            s for s in raw
            if s.get("sparql") and s.get("question")
        ]
        dropped = len(raw) - len(filtered)
        if dropped:
            print(f"  [{split_name}] Dropped {dropped} rows with empty question/SPARQL.")

        raw_path = Path(config.PATHS[path_key])
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(filtered, f, ensure_ascii=False, indent=2)
        print(f"  Wrote {len(filtered)} samples -> {raw_path}")

        annotated = annotate_dataset(filtered)
        if split_name == "train":
            links_path = Path(config.PATHS["lcquad_train_with_links"])
        else:
            links_path = Path(config.PATHS["lcquad_test_with_links"])

        with open(links_path, "w", encoding="utf-8") as f:
            json.dump(annotated, f, ensure_ascii=False, indent=2)

        n_ent = sum(len(s["gold_entities"]) for s in annotated)
        n_prop = sum(len(s["gold_properties"]) for s in annotated)
        print(
            f"  Wrote annotated -> {links_path} "
            f"(avg {n_ent / max(len(annotated), 1):.1f} entities, "
            f"{n_prop / max(len(annotated), 1):.1f} properties / sample)"
        )

    print("\nDone. Point training/eval at *_with_links.json files.")


def main():
    download_and_save()


if __name__ == "__main__":
    main()
