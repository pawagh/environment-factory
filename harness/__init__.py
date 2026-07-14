"""Harness package. Also home of the tiny .env loader so `cp .env.example
.env` actually works without adding a python-dotenv dependency."""

import os
from pathlib import Path


def load_dotenv(path: str = ".env") -> None:
    """Set KEY=VALUE pairs from a .env file into os.environ (existing
    environment variables win)."""
    env_file = Path(path)
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
