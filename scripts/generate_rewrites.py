"""Generate T1–T5 candidates for a trajectory sample. Review T1, T2 and T4 for
equivalence before using them as certified rewrites.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import default_rewrite_model
from pij.perturbation import generate_rewrites_for_dataset
from pij.policies import BASE_POLICY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", default="data/master_table.json",
                        help="Trajectory table (default data/master_table.json).")
    parser.add_argument("--output", default="results/rewrites.json",
                        help="Output JSON file (default results/rewrites.json).")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Generate rewrites for the first N items.")
    parser.add_argument("--model", default=None,
                        help=f"Rewrite model ID (default {default_rewrite_model()}).")
    args = parser.parse_args()

    with open(args.master) as f:
        master = json.load(f)
    print(f"Generating rewrites for {len(master) if not args.max_items else args.max_items} items "
          f"with {args.model or default_rewrite_model()}...")
    rewrites = generate_rewrites_for_dataset(
        master, args.output, BASE_POLICY,
        max_items=args.max_items, model=args.model,
    )
    print(f"Wrote {Path(args.output).name} ({len(rewrites)} rewrite sets)")


if __name__ == "__main__":
    main()
