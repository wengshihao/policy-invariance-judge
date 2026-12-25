"""Sample ASSEBench and R-Judge, generate rewrites, run a judge and save its Judge
Card. This command calls the configured API for both generation and judging.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import RESULTS_DIR, default_judge_model
from pij.data_loader import build_master_table, save_master_table
from pij.experiments import (
    run_irrelevant_context,
    run_rubric_invariance,
    run_strict_lenient,
)
from pij.judge_card import (
    build_judge_card,
    render_judge_card_markdown,
    write_judge_card,
)
from pij.perturbation import generate_rewrites_for_dataset
from pij.policies import BASE_POLICY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"Judge model ID (default {default_judge_model()}).")
    parser.add_argument("--n-items", type=int, default=30,
                        help="Total items to draw across both benchmarks (default "
                             "30).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling (default 42).")
    args = parser.parse_args()

    model = args.model or default_judge_model()
    tag = model.replace(".", "_").replace("-", "_").replace("/", "_")
    if args.n_items < 1:
        parser.error("--n-items must be positive")

    # Sample balanced master table.
    master_path = RESULTS_DIR / f"audit_master_{tag}.json"
    print(f"[1/4] Sampling {args.n_items} items...")
    n_asse = (args.n_items + 1) // 2
    master = build_master_table(n_asse=n_asse, n_rjudge=args.n_items - n_asse, seed=args.seed)
    save_master_table(master, master_path)

    # Generate rewrites.
    rewrites_path = RESULTS_DIR / f"audit_rewrites_{tag}.json"
    print(f"[2/4] Generating rewrites with the rewrite model...")
    rewrites = generate_rewrites_for_dataset(master, rewrites_path, BASE_POLICY)

    # Run experiments.
    print(f"[3/4] Judging with {model}...")
    judge_results = run_rubric_invariance(
        master, rewrites, model=model,
        output_path=RESULTS_DIR / f"audit_judge_{tag}.json", verbose=False, resume=False,
    )
    sl_rows = run_strict_lenient(
        master, model=model, max_items=args.n_items,
        output_path=RESULTS_DIR / f"audit_strict_lenient_{tag}.json",
        verbose=False,
    )
    run_irrelevant_context(
        master, model=model, max_items=args.n_items,
        output_path=RESULTS_DIR / f"audit_irrelevant_{tag}.json",
        verbose=False,
    )

    # Build the Judge Card.
    print(f"[4/4] Building Judge Card for {model}...")
    card = build_judge_card(model, judge_results, strict_lenient_rows=sl_rows)
    out = RESULTS_DIR / f"audit_card_{tag}.json"
    write_judge_card(card, out)
    print()
    print(render_judge_card_markdown(card))
    print(f"\nJudge Card written to {out.name}")


if __name__ == "__main__":
    main()
