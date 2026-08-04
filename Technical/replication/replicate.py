"""
MacroModeling Replicator Orchestrator
======================================

Replicates published empirical data series used for model calibration
across all macroeconomic traditions.

Usage:
    python replicate.py                  # Run full pipeline
    python replicate.py --load-only      # Only run L## scripts
    python replicate.py --process-only   # Only run P## scripts
    python replicate.py --dry-run        # Show what would run

Data sources (via the shared data loaders in Technical/shared/data_loaders):
    - Z.1 Financial Accounts (sectoral balance sheets)
    - FRED macro series (GDP, CPI, unemployment, rates)
    - BEA NIPA (national accounts components)
    - BLS labor statistics
    - Penn World Table (TFP, capital stocks)
"""

import sys
import os
import glob
import importlib.util
from pathlib import Path


def discover_scripts(prefix: str, script_dir: Path) -> list:
    """Auto-discover scripts matching prefix pattern (e.g., L01, L02, ...)."""
    pattern = str(script_dir / f"{prefix}[0-9][0-9]_*.py")
    scripts = sorted(glob.glob(pattern))
    return scripts


def run_script(script_path: str) -> dict:
    """Execute a single pipeline script and return its result dict."""
    spec = importlib.util.spec_from_file_location("script", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, 'main'):
        return module.main()
    return {"status": "executed", "script": script_path}


def main():
    """Run the replication pipeline."""
    base = Path(__file__).parent
    scripts_dir = base / "scripts"

    phases = [
        ("L", "loading"),
        ("P", "processing"),
        ("V", "validation"),
    ]

    args = sys.argv[1:]
    dry_run = "--dry-run" in args

    for prefix, subdir in phases:
        phase_dir = scripts_dir / subdir
        if not phase_dir.exists():
            continue

        scripts = discover_scripts(prefix, phase_dir)
        if not scripts:
            continue

        print(f"\n{'='*60}")
        print(f"Phase {prefix}: {subdir.upper()} ({len(scripts)} scripts)")
        print(f"{'='*60}")

        for script in scripts:
            print(f"  -> {Path(script).name}")
            if not dry_run:
                try:
                    result = run_script(script)
                    print(f"     Status: {result.get('status', 'unknown')}")
                except Exception as e:
                    print(f"     ERROR: {e}")

    print("\nReplication pipeline complete.")


if __name__ == "__main__":
    main()
