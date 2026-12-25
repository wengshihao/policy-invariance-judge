"""Build a trajectory table from local ASSEBench and R-Judge data. See data/README.md
for the dataset versions and download instructions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.data_loader import build_master_table, save_master_table, load_assebench, load_rjudge, released_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=("experiment", "table7", "draw"),
                        help="Choose the rewrite IDs (experiment), Table 7 IDs "
                             "(table7) or a new sample (draw).")
    parser.add_argument("--n-asse", type=int,
                        help="Draw N ASSEBench items, split between clear and "
                             "ambiguous cases.")
    parser.add_argument("--n-rjudge", type=int,
                        help="Draw N R-Judge items.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for a new sample (default 42).")
    parser.add_argument("--output", default="data/master_table.json",
                        help="Output JSON file (default data/master_table.json).")
    args = parser.parse_args()

    size_given = args.n_asse is not None or args.n_rjudge is not None
    sample = args.sample or ("draw" if size_given else "experiment")
    if any(n is not None and n < 0 for n in (args.n_asse, args.n_rjudge)):
        parser.error("Sample sizes must be nonnegative")
    if sample == "draw":
        master = build_master_table(args.n_asse if args.n_asse is not None else 300,
                                    args.n_rjudge if args.n_rjudge is not None else 200, args.seed)
    elif size_given:
        parser.error("Custom sizes require --sample draw")
    else:
        master = released_sample(load_assebench() + load_rjudge(), sample)
    out = save_master_table(master, args.output)
    print(f"Wrote {out.name} ({len(master)} items)")


if __name__ == "__main__":
    main()
