"""Build tables and figures from saved judge records. Use --live to collect new
responses.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from reproduce import _common as common

TABLES = ("table1_main_results", "table2_strict_lenient", "table3_judge_cards",
          "table4_dataset_ablation", "table5_per_transform_ci", "table6_clear_vs_ambiguous",
          "table7_irrelevant_context", "table8_cross_model")
PLOTS = ("figures_main", "figures_appendix", "figures_extra")


def collect(args):
    from pij.data_loader import load_assebench, load_rjudge, released_sample
    from pij.experiments import run_irrelevant_context, run_rubric_invariance, run_strict_lenient

    from pij.config import api_key
    api_key()
    master_path = DATA_DIR / "master_table.json"
    if master_path.exists():
        master = json.loads(master_path.read_text())
    else:
        master = released_sample(load_assebench() + load_rjudge())
    rewrites = json.loads(args.rewrites.read_text())
    by_id = {r["item_id"]: r for r in master}
    if len(by_id) != len(master):
        raise ValueError("Duplicate item IDs in master table")

    def select(kind, model, fallback):
        if model not in common.ANCHORS.values() and model != common.FRONTIER:
            return fallback[:args.max_items]
        requested = common._load(kind, model, common.RUNS / "main")[:args.max_items]
        missing = {r["item_id"] for r in requested} - by_id.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} {model} items. Use the experiment sample.")
        return [by_id[r["item_id"]] for r in requested]

    for model in common.PAPER_MODELS.values():
        items = select("judge", model, master)
        if {r["item_id"] for r in items} - {r["item_id"] for r in rewrites}:
            raise ValueError("Supply rewrites for every selected trajectory")
        run_rubric_invariance(items, rewrites, model=model, resume=False)
        if not args.skip_strict_lenient:
            threshold = select("strict_lenient", model, master[:200])
            run_strict_lenient(threshold, model=model, max_items=len(threshold))
        if not args.skip_irrelevant_context:
            context = select("irrelevant_context", model, master[:200])
            run_irrelevant_context(context, model=model, max_items=len(context))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true",
                      help="Send trajectories and policies to the configured API. "
                           "Calls may incur charges.")
    mode.add_argument("--skip-judge", action="store_true",
                      help="Use the included judge records (default).")
    mode.add_argument("--input-dir", type=Path,
                      help="Read all judge records from this results directory.")
    parser.add_argument("--models", nargs="+",
                        help="Analyze only the listed model IDs.")
    parser.add_argument("--max-items", type=int,
                        help="Limit each live experiment to the first N items.")
    parser.add_argument("--rewrites", type=Path, default=DATA_DIR / "rewrites_all.json",
                        help="JSON file of policy rewrites for live runs (default "
                             "data/rewrites_all.json).")
    parser.add_argument("--skip-strict-lenient", action="store_true",
                        help="Skip threshold comparisons and analyses that require "
                             "them.")
    parser.add_argument("--skip-irrelevant-context", action="store_true",
                        help="Skip the T6 experiment and its table.")
    parser.add_argument("--skip-tables", action="store_true",
                        help="Skip table generation.")
    parser.add_argument("--skip-figures", action="store_true",
                        help="Skip plot generation.")
    args = parser.parse_args()
    if args.max_items is not None and (not args.live or args.max_items <= 0):
        parser.error("--max-items requires --live and a positive count")
    if args.models:
        labels = {v: k for k, v in common.main_models().items()}
        common.PAPER_MODELS = {labels.get(model, model): model for model in args.models}
    if args.input_dir:
        os.environ["PIJ_INPUT_DIR"] = str(args.input_dir.resolve())
    if args.live:
        os.environ["PIJ_INPUT_DIR"] = str(RESULTS_DIR)
        collect(args)
    print("Using the included judge records." if common.use_archive() else "Using local experiment results.")
    recipes = []
    if not args.skip_tables:
        recipes.extend(TABLES)
        if common.bundled():
            recipes += ["sample", "rewrite_validation", "inference", "appendix"]
    if not args.skip_figures:
        recipes.extend(PLOTS)
    if args.skip_strict_lenient:
        recipes = [s for s in recipes if s not in ("table2_strict_lenient", "table3_judge_cards",
                                                   "figures_appendix", "figures_extra")]
    if args.skip_irrelevant_context:
        recipes = [s for s in recipes if s != "table7_irrelevant_context"]
    for name in recipes:
        print(f"\n[{name}]")
        importlib.import_module(f"reproduce.{name}").main()
    if not args.skip_tables:
        print(f"\nTables written to {RESULTS_DIR.name}")
    if not args.skip_figures:
        print(f"Figures written to {FIGURES_DIR.name}")


if __name__ == "__main__":
    main()
