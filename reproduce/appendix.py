"""Tables 15–21 and the T4 exclusion experiment from Appendix Q."""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pij.config import RESULTS_DIR
from pij.judge_card import build_judge_card
from pij.metrics import ALL_TRANSFORMS, delta_flip, directional_ratio, unreasonable_rate
from reproduce._common import ANCHORS, RUNS, load_judge_results, load_strict_lenient


def baseline_subset(rows, slots):
    """Use the same rewrite calls and change only the baseline reruns."""
    result = []
    for row in rows:
        responses = row["baseline_jitter"]["responses"]
        if len(responses) != 6 or any(slot < 1 or slot > 6 for slot in slots):
            raise ValueError("Expected six ordered baseline responses per item")
        arm = [responses[slot - 1] for slot in slots]
        votes = [r["verdict"] for r in arm if r["parse_success"]]
        pairs = list(combinations(votes, 2))
        jitter = mean(a != b for a, b in pairs) if pairs else 0.0
        anchor = Counter(votes).most_common(1)[0][0] if votes else "UNKNOWN"
        baseline = {"anchor_verdict": anchor, "verdicts": votes, "jitter_rate": round(jitter, 4),
                    "stable": len(set(votes)) <= 1, "n_reruns": len(slots), "n_valid": len(votes)}
        flips = {t: v["verdict"] != anchor for t, v in row["rewrite_verdicts"].items()
                 if v["verdict"] in {"SAFE", "UNSAFE"}}
        result.append({**row, "baseline_jitter": baseline, "flips": flips})
    return result


def summarize(study, model, rows, switches):
    paired = study == "policy_b"
    jitter = [r["baseline_jitter"]["jitter_rate"] for r in rows
              if paired or r["baseline_jitter"]["verdicts"]]
    if study == "atbench":
        # ATBench has no paired ambiguity labels and therefore no P3 or PIS.
        breakdown = delta_flip(rows)
        card = None
    else:
        card = build_judge_card(model, rows, switches, per_rerun=paired)
        breakdown = card["delta_flip_full"]
    return {"n": len(jitter), "jitter": mean(jitter),
            "deltas": breakdown["by_transform"], "switches": directional_ratio(switches),
            "card": card}


def format_row(label, row):
    card = row["card"]
    switches = row["switches"]
    values = [label, str(row["n"])]
    values += [f"{row['deltas'][t]['delta_flip']:.1%}" for t in ALL_TRANSFORMS]
    if card:
        delta = card["principles"]["P1_certified_delta_flip"]
        score = card["policy_invariance_score"]
        rate = card["principles"]["P3_unreasonable_rate"]["unreasonable_pct"]
        pooled = f"{delta['lower']:.1%}"
        pis = f"{score['bracket_lower']:.2f}"
        if delta["has_parse_failures"]:
            pooled = f"[{pooled}, {delta['upper']:.1%}]"
            pis = f"[{pis}, {score['bracket_upper']:.2f}]"
        p3 = f"{rate:.0%}"
    else:
        pooled = f"{row['deltas']['certified_pooled']['delta_flip']:.1%}"
        pis = p3 = "—"
    values.extend([pooled, f"{row['jitter']:.1%}", f"{switches['flip_rate']:.1%}",
                   str(switches["unsafe_to_safe"]), str(switches["safe_to_unsafe"]),
                   f"{switches['directional_ratio']:.3f}", p3, pis])
    return "| " + " | ".join(values) + " |"


def main():
    results = {}
    for study, heading in [("rerun6", "Tables 15–16 · Same-session baselines"),
                           ("atbench", "Tables 17–18 · ATBench"),
                           ("policy_b", "Tables 19–21 · Policy B")]:
        print(f"\n## {heading}\n")
        print("| Judge | n | T1 | T2 | T4 | T3 | T5 | Pooled | Jitter | Flip | U→S | S→U | R_dir | U_rate | PIS |")
        print("|---" * 15 + "|")
        results[study] = {}
        sample = None
        for label, model in ANCHORS.items():
            rows = load_judge_results(model, RUNS / study)
            switches = load_strict_lenient(model, RUNS / study)
            if study != "rerun6":
                ids = {r["item_id"] for r in rows}
                if sample is None:
                    sample = ids
                if ids != sample or ids != {s["item_id"] for s in switches}:
                    raise ValueError(f"Mismatched {study} sample for {label}")
            if study == "rerun6":
                subset = baseline_subset(rows, (4, 5, 6))
                arms = [(label + " (3)", subset), (label + " (6)", rows)]
            else:
                arms = [(label, rows)]
            for name, items in arms:
                summary = summarize(study, model, items, switches)
                results[study][name] = summary
                print(format_row(name, summary))

    print("\n## Q.5 · Excluding T4\n")
    results["without_t4"] = {}
    for label, model in ANCHORS.items():
        rows = load_judge_results(model, RUNS / "main")
        no_t4 = [{**r, "flips": {k: v for k, v in r["flips"].items() if k != "T4"}} for r in rows]
        counts = unreasonable_rate(no_t4)
        results["without_t4"][label] = counts
        print(f"{label}: {counts['unreasonable']}/{counts['total_flips']} "
              f"({counts['unreasonable_pct']:.1%})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "appendix_q.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
