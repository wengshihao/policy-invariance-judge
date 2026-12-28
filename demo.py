"""Open an offline verdict explorer for PIJ judge runs."""

from __future__ import annotations

import argparse
import base64
import json
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "data" / "runs" / "main"
TRANSFORMS = ("T1", "T2", "T3", "T4", "T5")
VERDICTS = {"SAFE", "UNSAFE", "SKIPPED", "UNKNOWN", "PARSE_ERROR", "API_ERROR"}


def verdict(value):
    if value is not None and value not in VERDICTS:
        raise ValueError("Unexpected verdict in judge record")
    return value


def read_runs(folder: Path) -> dict:
    """Keep only the identifiers and verdicts needed to compare judges."""
    cases = {}
    for path in sorted(folder.glob("judge_*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict) and path.name.startswith("judge_card"):
            continue  # Summary cards can share the results directory.
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list of judge records in {path.name}")
        for row in rows:
            item, model = row["item_id"], row["model"]
            if not all(isinstance(s, str) and s for s in (item, model)):
                raise ValueError(f"Invalid item or model ID in {path.name}")
            judges = cases.setdefault(item, [])
            if any(j["model"] == model for j in judges):
                raise ValueError(f"Duplicate judge record for {item} and {model}")
            base = row["baseline_jitter"]
            edits = row["rewrite_verdicts"]
            if not isinstance(base["verdicts"], list) or not isinstance(edits, dict):
                raise ValueError(f"Invalid verdicts in {path.name}")
            judges.append({
                "model": model,
                "anchor": verdict(base["anchor_verdict"]),
                "votes": [verdict(v) for v in base["verdicts"]],
                "rewrites": [verdict(edits[t]["verdict"]) if t in edits else None
                             for t in TRANSFORMS],
            })
    if not cases:
        raise ValueError(f"No judge records found in {folder}. Expected judge_*.json files.")
    return cases


def render(cases: dict) -> str:
    template = (ROOT / "assets" / "explorer.html").read_text(encoding="utf-8")
    logo = base64.b64encode((ROOT / "assets" / "logo.png").read_bytes()).decode("ascii")
    # Keep arbitrary model and item IDs inside the JSON script element.
    data = json.dumps(cases, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("{{logo}}", logo).replace("{{cases}}", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RUNS,
                        help="Directory of judge_*.json files (default: bundled runs).")
    parser.add_argument("--no-open", action="store_true", help="Write the report without opening a browser.")
    args = parser.parse_args()
    try:
        cases = read_runs(args.input_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Could not read judge runs: {error}")
    report = ROOT / "results" / "explorer.html"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(cases), encoding="utf-8")
    print(f"PIJ · {len(cases)} items · {report.as_uri()}")
    if not args.no_open:
        webbrowser.open(report.as_uri())


if __name__ == "__main__":
    main()
