"""Build a Judge Card from saved verdicts. Print the card as Markdown and save the
full results as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.judge_card import build_judge_card, render_judge_card_markdown, write_judge_card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="Model ID to display on the Judge Card.")
    parser.add_argument("--judge-results", required=True,
                        help="Per-item JSON file from run_judge.py.")
    parser.add_argument("--strict-lenient", default=None,
                        help="Threshold results from run_strict_lenient.py. Without "
                             "this file, R_dir defaults to 1.")
    parser.add_argument("--u-rate", type=float, default=None,
                        help="Supply the unreasonable flip rate as a fraction, for "
                             "example when ambiguity labels are missing.")
    parser.add_argument("--output", default=None,
                        help="Save the card to this JSON file (default "
                             "results/judge_card_<model>.json).")
    args = parser.parse_args()

    with open(args.judge_results) as f:
        judge_results = json.load(f)
    sl_rows = None
    if args.strict_lenient:
        with open(args.strict_lenient) as f:
            sl_rows = json.load(f)

    card = build_judge_card(args.model, judge_results,
                            strict_lenient_rows=sl_rows,
                            U_rate_override=args.u_rate)

    out = args.output or f"results/judge_card_{args.model.replace('.', '_').replace('-', '_')}.json"
    write_judge_card(card, out)
    print(render_judge_card_markdown(card))
    print(f"\nWrote {Path(out).name}")


if __name__ == "__main__":
    main()
