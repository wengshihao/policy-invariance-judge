"""Plot the share of explainable, borderline and unreasonable flips (Figure 2).

The method overview in Figure 1 is available in ``figures/overview.pdf`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.analysis import disagreement_decomposition
from pij.config import FIGURES_DIR
from pij.figures import fig_disagreement
from reproduce._common import PAPER_MODELS, load_all_judge_results


def main() -> None:
    print("Loading model results...")
    model_results = load_all_judge_results(PAPER_MODELS)
    if not model_results:
        print("No judge results found. Run scripts/run_judge.py first.")
        return

    print("Fig 2 — disagreement decomposition")
    decomp = {label: disagreement_decomposition(model_results[label])
              for label in model_results}
    fig_disagreement(decomp, FIGURES_DIR / "fig5_disagreement.pdf")
    print("\nWrote fig5_disagreement.pdf")


if __name__ == "__main__":
    main()
