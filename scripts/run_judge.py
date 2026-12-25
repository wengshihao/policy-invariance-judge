"""Run a judge on the base policy and each eligible rewrite. Repeated baseline calls
measure how often the judge disagrees with itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import default_judge_model
from pij.experiments import run_rubric_invariance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"Judge model ID (default {default_judge_model()}).")
    parser.add_argument("--master", default="data/master_table.json",
                        help="Trajectory table (default data/master_table.json).")
    parser.add_argument("--rewrites", default="data/rewrites_all.json",
                        help="Rewrites keyed by item ID (default "
                             "data/rewrites_all.json).")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Evaluate only the first N items.")
    parser.add_argument("--n-jitter", type=int, default=3,
                        help="Number of calls per item with the base policy (default "
                             "3).")
    parser.add_argument("--output", default=None,
                        help="Save verdicts to this JSON file (default "
                             "results/judge_<model>.json).")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start a new run and overwrite any existing checkpoint "
                             "at the output path.")
    args = parser.parse_args()

    with open(args.master) as f:
        master = json.load(f)
    with open(args.rewrites) as f:
        rewrites = json.load(f)

    run_rubric_invariance(
        master, rewrites,
        model=args.model,
        n_jitter_reruns=args.n_jitter,
        max_items=args.max_items,
        output_path=args.output,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
