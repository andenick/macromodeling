#!/usr/bin/env python3
"""Check that this repository is ready to run (Portable Paths Standard, section 3).  Standard library only.

For every variable listed in ``.env.example`` it prints ``OK <name>`` or ``MISSING <name>: <how to fix>``.
Names in REQUIRED_PATHS must be set and point to something that exists; if one is not, the exit code is 1.
A value comes from the real environment first, then from ``.env`` in the repository root.

``--root <dir>`` overrides the repository root (used by tests).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# The models and the test suite need no data folder; DATA_ROOT, FRED_API_KEY and DATA_KEYS are optional.
REQUIRED_PATHS: list[str] = []


def parse_env_text(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines; ``export`` prefix, quotes and # comment lines are allowed."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, _, value = s.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[re.sub(r"^export\s+", "", key.strip())] = value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the setup of this repository.")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="repository root")
    args = ap.parse_args(argv)
    root = Path(args.root)
    example = root / ".env.example"
    if not example.is_file():
        print(f"MISSING .env.example: create it in {root.name or 'the repository root'} listing every variable the code reads")
        return 1
    dotenv_file = root / ".env"
    dotenv = parse_env_text(dotenv_file.read_text(encoding="utf-8")) if dotenv_file.is_file() else {}
    names = list(parse_env_text(example.read_text(encoding="utf-8")))
    for name in REQUIRED_PATHS:
        if name not in names:
            names.append(name)
    failed = 0
    for name in names:
        value = os.environ.get(name) or dotenv.get(name)
        required = name in REQUIRED_PATHS
        if not value:
            print(f"MISSING {name}: set the environment variable {name} or add it to .env (see .env.example)"
                  + ("" if required else " [optional]"))
            failed += 1 if required else 0
            continue
        if name in ("DATA_ROOT",) and not (root / value).expanduser().exists():
            print(f"MISSING {name}: {name} is set but the folder does not exist; create it or fix the value"
                  + ("" if required else " [optional]"))
            failed += 1 if required else 0
            continue
        print(f"OK {name}")
    print("setup check:", "FAILED" if failed else "passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
