"""Item-clustered inference and agreement statistics for the four anchor judges."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, chi2_contingency, fisher_exact
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import DATA_DIR, RESULTS_DIR
from pij.metrics import ALL_TRANSFORMS, CERTIFIED
from reproduce._common import ANCHORS, bundled, load_all_judge_results
from reproduce._original_inference import gap1_mixed_effects

VALID = {"SAFE", "UNSAFE"}


def agreement(rows, transform):
    """Cohen's kappa and the uncorrected flip rate on the same valid pairs."""
    table = Counter((r["baseline_jitter"]["anchor_verdict"],
                     r["rewrite_verdicts"].get(transform, {}).get("verdict")) for r in rows)
    a, b, c, d = (table[x, y] for x in ("SAFE", "UNSAFE") for y in ("SAFE", "UNSAFE"))
    n = a + b + c + d
    expected = (a+b)*(a+c) + (c+d)*(b+d)
    return {
        "n": n, "safe_to_unsafe": b, "unsafe_to_safe": c,
        "flip_rate": (b+c) / n if n else None,
        "cohen_kappa": 1 - n*(b+c)/(n*n-expected) if expected < n*n else None,
        "direction_p": float(binomtest(b, b+c).pvalue) if b+c else None,
    }


def annotation_agreement(histogram):
    """Fleiss' kappa from counts of items with 0, 1, 2 or 3 clear votes."""
    if set(histogram) != {"0", "1", "2", "3"} or any(
        type(v) is not int or v < 0 for v in histogram.values()
    ):
        raise ValueError("Expected nonnegative item counts for each vote split")
    n = sum(histogram.values())
    clear = sum(int(k) * count for k, count in histogram.items())
    if not 0 < clear < 3 * n:
        raise ValueError("Fleiss' kappa requires votes in both categories")
    # A unanimous vote gives three agreeing pairs, a split vote gives one.
    unanimous = histogram["0"] + histogram["3"]
    observed = (3 * unanimous + n - unanimous) / (3 * n)
    expected = (clear / (3 * n)) ** 2 + ((3 * n - clear) / (3 * n)) ** 2
    return {"n": n, "fleiss_kappa": (observed - expected) / (1 - expected)}


def near_equivalence(counts):
    """Pool T3 and T5 using the number of pairs rated for each transform."""
    if set(counts) != {"T3", "T5"} or any(
        type(row["n"]) is not int or type(row["preserved"]) is not int
        or row["n"] <= 0 or not 0 <= row["preserved"] <= row["n"]
        for row in counts.values()
    ):
        raise ValueError("Invalid T3/T5 rating counts")
    n = sum(row["n"] for row in counts.values())
    preserved = sum(row["preserved"] for row in counts.values())
    return {"n": n, "preserved": preserved, "perturbation_success": (n - preserved) / n}


def original_tests(models):
    """Run the original C1 and C4 routine with the study's model IDs."""
    results = gap1_mixed_effects({model_id: models[label] for label, model_id in ANCHORS.items()})
    if "c1_formal_test" not in results:
        raise RuntimeError(results.get("error", "No observations for the original C1 test"))
    test = results["c1_formal_test"]
    if "chi2" in test:
        method = "pooled_yates"
        print(f"C1 fallback (pooled, Yates corrected), n = {test['n_obs']}, "
              f"χ² = {test['chi2']:.6f}, p = {test['pvalue']:.3g}")
    else:
        method = "gee"
        print(f"C1 (GEE), n = {test['n_obs']}, p = {test['rewrite_pvalue']:.3g}")
    return {"c1_method": method, "gap1_mixed_effects": results}


def regression(models):
    """Compute Wald tests directly from the fitted coefficients and robust SEs."""
    observations = []
    for judge, rows in enumerate(models.values()):
        for row in rows:
            base = row["baseline_jitter"]
            if base["anchor_verdict"] not in VALID:
                continue
            key = (row["item_id"], judge, int(row["metadata"]["ambiguity"] == "ambiguous"))
            observations.extend((*key, 0, int(v != base["anchor_verdict"]))
                                for v in base["verdicts"] if v in VALID)
            observations.extend((*key, 1, int(flip)) for t, flip in row["flips"].items()
                                if t in CERTIFIED)

    ids, judges, amb, rewrite, y = zip(*observations)
    groups = np.unique(ids, return_inverse=True)[1]
    judges, amb, rewrite, y = map(np.asarray, (judges, amb, rewrite, y))
    design = np.column_stack([np.ones(len(y)), rewrite, amb, rewrite * amb])

    def fit(x):
        model = GEE(y, x, groups=groups, family=Binomial(), cov_struct=Exchangeable())
        result = model.fit(cov_type="robust")
        if not result.converged:
            raise RuntimeError("GEE failed to converge")
        wald = float(result.tvalues[1] ** 2)
        return {"rewrite_coef": float(result.params[1]), "robust_se": float(result.bse[1]),
                "wald_chi2": wald, "df": 1, "p": float(chi2.sf(wald, 1))}

    def contingency(mask):
        return np.bincount(2 * rewrite[mask] + y[mask], minlength=4).reshape(2, 2)

    counts = contingency(slice(None))
    stat, p, _, _ = chi2_contingency(counts, correction=True)
    exact = {}
    for j, label in enumerate(models):
        odds, fisher_p = fisher_exact(contingency(judges == j))
        exact[label] = {"odds_ratio": float(odds), "p": float(fisher_p)}
    return {
        "observations": len(y), "items": int(groups.max() + 1),
        "gee": fit(design),
        "gee_with_judge_effects": fit(np.column_stack([design, np.eye(len(models))[judges, 1:]])),
        "pooled_yates": {"counts": counts.tolist(), "chi2": float(stat), "p": float(p)},
        "fisher": exact,
    }


def main():
    models = load_all_judge_results()
    stats = original_tests(models) if bundled() else {}
    stats.update(regression(models))
    stats["agreement"] = {name: {t: agreement(rows, t) for t in ALL_TRANSFORMS}
                          for name, rows in models.items()}
    if bundled():
        counts = json.loads((DATA_DIR / "annotations/summary.json").read_text(encoding="utf-8"))
        stats["ambiguity"] = annotation_agreement(counts["ambiguity"]["items_by_clear_votes"])
        stats["near_equivalence"] = near_equivalence(counts["near_equivalence"])
        print(f"Ambiguity ratings, Fleiss κ = {stats['ambiguity']['fleiss_kappa']:.3f}")
        print(f"T3/T5 perturbation success = {stats['near_equivalence']['perturbation_success']:.1%}")
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    out = RESULTS_DIR / "inference.json"
    out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(f"Inference, {stats['observations']} observations in {stats['items']} items")
    for name in ("gee", "gee_with_judge_effects", "pooled_yates"):
        print(f"{name:25}  chi² = {stats[name].get('wald_chi2', stats[name].get('chi2')):.3f}"
              f"  p = {stats[name]['p']:.3g}")
    print("\n| Judge | Transform | Pairs | Flip rate | Cohen’s κ |")
    print("|---|---|---:|---:|---:|")
    for label, group in stats["agreement"].items():
        for t, a in group.items():
            kappa = "—" if a["cohen_kappa"] is None else f"{a['cohen_kappa']:.3f}"
            rate = "—" if not a["n"] else f"{a['flip_rate']:.1%}"
            print(f"| {label} | {t} | {a['n']} | {rate} | {kappa} |")


if __name__ == "__main__":
    main()
