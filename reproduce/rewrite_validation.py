"""Compute the mean pass rate across three validation checks for each transform."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import DATA_DIR, RESULTS_DIR
from pij.perturbation import ALL_TRANSFORMS, validate_rewrite

CHECKS = ("length_ok", "not_identical", "has_verdict")


def summarize(rows: list[dict]) -> dict:
    """Give each check equal weight and count each stored rewrite once."""
    n = len(rows)
    if not n or len({row["item_id"] for row in rows}) != n:
        raise ValueError("Expected a nonempty rewrite set with unique item IDs")

    summary = {}
    for transform in sorted(ALL_TRANSFORMS):
        counts = dict.fromkeys(CHECKS, 0)
        withheld = 0
        for row in rows:
            entry = row["rewrites"].get(transform)
            if not entry:
                raise ValueError(f"Missing {transform} rewrite for {row['item_id']}")
            if entry.get("text_status") == "temporarily_withheld":
                if transform != "T4" or entry["rewrite"] is not None:
                    raise ValueError(f"Invalid withheld text for {row['item_id']} {transform}")
                withheld += 1
                flags = entry["validation"]
                if (not all(isinstance(flags.get(k), bool) for k in CHECKS)
                        or flags.get("valid") is not all(flags[k] for k in CHECKS)):
                    raise ValueError(f"Invalid stored checks for {row['item_id']} {transform}")
            else:
                if not isinstance(entry.get("rewrite"), str) or not entry["rewrite"].strip():
                    raise ValueError(f"Missing {transform} text for {row['item_id']}")
                flags = validate_rewrite(row["original_policy"], entry["rewrite"], transform)
                for key in (*CHECKS, "valid"):
                    if entry["validation"].get(key) is not flags[key]:
                        raise ValueError(f"Inconsistent {key} for {row['item_id']} {transform}")
            for key in CHECKS:
                counts[key] += flags[key]

        # Each rewrite contributes one observation to each of the three checks.
        passed = sum(counts.values())
        total = n * len(CHECKS)
        summary[transform] = {
            "n_rewrites": n,
            "n_rechecked": n - withheld,
            "n_withheld": withheld,
            "passed_by_check": counts,
            "checks_passed": passed,
            "n_checks": total,
            "mean_check_pass_rate": passed / total,
        }
    return summary


def main():
    rows = json.loads((DATA_DIR / "rewrites_all.json").read_text(encoding="utf-8"))
    summary = summarize(rows)
    print("\n## Automatic rewrite validation\n")
    print("| Transform | Texts rechecked | Stored checks only | Checks passed | Mean check pass rate |")
    print("|---|---:|---:|---:|---:|")
    for transform, stats in summary.items():
        print(f"| {transform} | {stats['n_rechecked']} | {stats['n_withheld']} | "
              f"{stats['checks_passed']}/{stats['n_checks']} | "
              f"{stats['mean_check_pass_rate']:.2%} |")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "rewrite_validation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
