"""Count the items in Table 7 and list the IDs used by each judge."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import DATA_DIR, RESULTS_DIR
from reproduce._common import RUNS, load_judge_results, main_models


def main():
    with (DATA_DIR / "sample.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["item_id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate item ID in sample.csv")
    rewrites = json.loads((DATA_DIR / "rewrites_all.json").read_text())
    available = {r["item_id"] for r in rewrites}
    summary = {}
    print("\n## Table 7 · Sample composition\n")
    print("| Dataset | Items | Clear | Ambiguous | Unlabeled | Safe | Unsafe |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label in ("assebench", "rjudge", "combined"):
        group = [r for r in rows if label == "combined" or r["dataset"] == label]
        amb = Counter(r["ambiguity"] for r in group)
        gold = Counter(r["gold_label_strict"] for r in group)
        summary[label] = {"items": len(group), "clear": amb["clear"],
                          "ambiguous": amb["ambiguous"], "unlabeled": amb["unknown"],
                          "safe": gold["0"], "unsafe": gold["1"]}
        print(f"| {label} | " + " | ".join(map(str, summary[label].values())) + " |")
    runs = {}
    for label, model in main_models().items():
        batch = load_judge_results(model, RUNS / "main")
        batch_ids = [r["item_id"] for r in batch]
        if not set(batch_ids) <= available:
            raise ValueError(f"Missing rewrites for {label}")
        runs[label] = batch_ids
    out = {"sample": summary, "judge_item_ids": runs,
           "sample_only": sorted(ids - available), "rewrite_only": sorted(available - ids)}
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    (RESULTS_DIR / "sample.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
