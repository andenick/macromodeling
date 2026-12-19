"""The one place that resolves file locations for this repository (Portable Paths Standard, section 2).

Precedence, highest first: command-line value, environment variable, ``.env`` in the repository
root (the real environment wins), then a neutral default inside the repository.  Defaults are
relative to the repository root, which comes from this file's location, never the working directory.

The data loaders under ``Technical/shared/data_loaders/`` and ``Technical/replication/`` already read
``DATA_ROOT`` from the environment; this module gives scripts and ``scripts/check_setup.py`` the same
answer in one place.

>>> import os
>>> os.environ["DEMO_ROOT"] = "/from/env"
>>> resolve("DEMO_ROOT", "data").as_posix()
'/from/env'
>>> del os.environ["DEMO_ROOT"]
>>> resolve("DEMO_ROOT", "data") == REPO_ROOT / "data"
True
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parent


class MissingPathError(RuntimeError):
    """A required root is not set or does not exist."""


def parse_env_text(text: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines (``export`` prefix, quotes and # comment lines allowed)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, value = s.partition("=")
        key = re.sub(r"^export\s+", "", key.strip())
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key] = value
    return out


def _dotenv() -> Mapping[str, str]:
    p = REPO_ROOT / ".env"
    return parse_env_text(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _anchor(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve(name: str, default: Optional[str] = None, cli: Optional[str] = None) -> Optional[Path]:
    """Return the location for ``name`` following the precedence above, or None when nothing is set."""
    if cli:
        return Path(cli).expanduser()
    if os.environ.get(name):
        return Path(os.environ[name]).expanduser()
    dotenv = _dotenv()
    if dotenv.get(name):
        return _anchor(dotenv[name])
    return _anchor(default) if default else None


def require(name: str, default: Optional[str] = None, cli: Optional[str] = None, must_exist: bool = True) -> Path:
    """Like ``resolve`` but fail loudly: name the variable to set and point to ``.env.example``."""
    path = resolve(name, default, cli)
    if path is None or (must_exist and not path.exists()):
        where = f" ({path})" if path is not None else ""
        raise MissingPathError(
            f"{name} is not set or does not exist{where}. Set the environment variable {name} "
            f"(see .env.example in the repository root), or pass it on the command line.")
    return path


# Local data tree for the ALFRED / Z.1 / FRED loaders.  Optional: the loaders fall back to Inputs/Data.
DATA_ROOT = resolve("DATA_ROOT", "Inputs/Data")

if __name__ == "__main__":
    print(f"REPO_ROOT {REPO_ROOT}")
    print(f"DATA_ROOT {DATA_ROOT}")
