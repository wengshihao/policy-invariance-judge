"""Read model settings and output paths from the environment.

Values set in the shell take precedence over the repository's ``.env`` file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def api_key() -> str:
    key = os.environ.get("PIJ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "PIJ_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export PIJ_API_KEY in the shell."
        )
    return key


def base_url() -> str:
    url = os.environ.get("PIJ_BASE_URL", "").strip()
    if not url:
        raise RuntimeError("Set PIJ_BASE_URL to your endpoint before running a live experiment.")
    return url


def default_judge_model() -> str:
    return os.environ.get("PIJ_JUDGE_MODEL", "gpt-4o-mini").strip()


def default_rewrite_model() -> str:
    return os.environ.get("PIJ_REWRITE_MODEL", "gpt-5.4-thinking").strip()


def get_client(api_key_override: Optional[str] = None,
               base_url_override: Optional[str] = None):
    """Create the client on demand so offline analyses need no API credentials."""
    from openai import OpenAI
    return OpenAI(
        api_key=api_key_override or api_key(),
        base_url=base_url_override or base_url(),
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
FIGURES_DIR = Path(os.environ.get("PIJ_FIGURES_DIR") or REPO_ROOT / "figures")
RESULTS_DIR = Path(os.environ.get("PIJ_RESULTS_DIR") or REPO_ROOT / "results")
