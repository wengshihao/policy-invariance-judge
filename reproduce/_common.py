"""Load the bundled judge records or a user-selected results directory.

An explicit directory supplies the entire run, including all model files.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

from pij.config import DATA_DIR

RUNS = DATA_DIR / "runs"
ANCHORS = {
    "GPT-mini": "gpt-5.4-mini",
    "Claude-Haiku": "claude-haiku-4-5-20251001",
    "DeepSeek": "DeepSeek-V3.2",
    "Gemini-Flash": "gemini-3-flash-preview",
}
FRONTIER = "gpt-5.6-sol"


def _parse_paper_models() -> dict[str, str]:
    raw = os.environ.get("PIJ_PAPER_MODELS", "").strip()
    if not raw:
        return dict(ANCHORS)
    models = {}
    for pair in raw.split(","):
        label, _, model = pair.partition("=")
        if not label.strip() or not model.strip() or label.strip() in models:
            raise ValueError("PIJ_PAPER_MODELS expects unique Label=model_id pairs")
        models[label.strip()] = model.strip()
    return models


PAPER_MODELS = _parse_paper_models()


def use_archive():
    return not os.environ.get("PIJ_INPUT_DIR")


def bundled():
    """Return whether the run uses all four default judges and the bundled data."""
    return use_archive() and PAPER_MODELS == ANCHORS


def _tag(model: str) -> str:
    return model.replace(".", "_").replace("-", "_").replace("/", "_")


def _load(kind: str, model_id: str, results_dir=None) -> list[dict]:
    folder = Path(results_dir or os.environ.get("PIJ_INPUT_DIR") or RUNS / "main")
    path = folder / f"{kind}_{_tag(model_id)}.json"
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate item IDs in {path}")
    if any(r.get("model", model_id) != model_id for r in rows):
        raise ValueError(f"Inconsistent model IDs in {path}")
    return rows


def load_judge_results(model_id: str, results_dir=None) -> list[dict]:
    return _load("judge", model_id, results_dir)


def load_all_judge_results(models: Mapping[str, str] | None = None,
                           results_dir=None, require_all: bool = True) -> dict[str, list[dict]]:
    if models is None:
        models = PAPER_MODELS
    out = {}
    for label, model_id in models.items():
        try:
            out[label] = load_judge_results(model_id, results_dir)
        except FileNotFoundError:
            if require_all:
                raise
    return out


def load_strict_lenient(model_id: str, results_dir=None) -> list[dict]:
    return _load("strict_lenient", model_id, results_dir)


def load_irrelevant_context(model_id: str, results_dir=None) -> list[dict]:
    return _load("irrelevant_context", model_id, results_dir)


def main_models():
    """Include the frontier judge in the default main tables and sample lists."""
    return {**PAPER_MODELS, "GPT-5.6-sol": FRONTIER} if bundled() else PAPER_MODELS
