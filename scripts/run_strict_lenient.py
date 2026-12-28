"""Compare verdicts under strict and lenient policies that cover the same risks.
Count switches in both directions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import default_judge_model
from pij.experiments import run_strict_lenient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"Judge model ID (default {default_judge_model()}).")
    parser.add_argument("--master", default="data/master_table.json",
                        help="Trajectory table (default data/master_table.json).")
    parser.add_argument("--max-items", type=int, default=200,
                        help="Evaluate the first N items (default 200).")
    parser.add_argument("--output", default=None,
                        help="Output file for paired strict and lenient verdicts.")
    args = parser.parse_args()

    with open(args.master) as f:
        master = json.load(f)
    run_strict_lenient(master, model=args.model,
                       max_items=args.max_items, output_path=args.output)


if __name__ == "__main__":
    main()
