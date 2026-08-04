"""
L01: Load Calibration Targets
===============================

Reads series_registry.json and loads calibration data.
For each series: loads from the local data store if available, otherwise
generates a SYNTHETIC placeholder with roughly the right statistical shape.

Synthetic series are fabricated. They are not observations of anything and
must never be reported as if they were. Every artifact this script writes
records, per series, whether the values are ``observed`` or ``synthetic``:

  * ``calibration_targets.csv``            data, with a '#' provenance header
  * ``calibration_targets_provenance.csv`` one row per series (data_kind, source)

Downstream (P01, V01) propagates that flag, and V01 refuses to report a
passing benchmark check for a series built from fabricated input.

Output: data/raw-data/calibration_targets.csv
        data/raw-data/calibration_targets_provenance.csv
"""

import hashlib
import json
import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict


OBSERVED = 'observed'
SYNTHETIC = 'synthetic'

# The source string written for any fabricated series. It deliberately does not
# name a statistical agency: nothing was loaded from one.
SYNTHETIC_SOURCE = 'SYNTHETIC (fabricated placeholder - no empirical data loaded)'


# Key US macro calibration targets with expected properties
DEFAULT_TARGETS = {
    'GDP_real': {'mean': 15000, 'std': 2000, 'trend': 0.02, 'source': 'FRED:GDPC1'},
    'consumption': {'mean': 10000, 'std': 1500, 'trend': 0.02, 'source': 'FRED:PCECC96'},
    'investment': {'mean': 3000, 'std': 500, 'trend': 0.02, 'source': 'FRED:GPDIC1'},
    'govt_spending': {'mean': 2800, 'std': 300, 'trend': 0.015, 'source': 'FRED:GCEC1'},
    'unemployment': {'mean': 5.5, 'std': 1.5, 'trend': 0.0, 'source': 'FRED:UNRATE'},
    'inflation_cpi': {'mean': 3.0, 'std': 2.0, 'trend': 0.0, 'source': 'FRED:CPIAUCSL'},
    'fed_funds': {'mean': 4.5, 'std': 3.0, 'trend': 0.0, 'source': 'FRED:FEDFUNDS'},
    'wages_real': {'mean': 25, 'std': 3, 'trend': 0.01, 'source': 'FRED:LES1252881600Q'},
    'profit_share': {'mean': 0.37, 'std': 0.03, 'trend': 0.003, 'source': 'BEA:A445RC1Q027SBEA'},
    'labour_share': {'mean': 0.63, 'std': 0.03, 'trend': -0.003, 'source': 'FRED:PRS85006173'},
    'C_GDP_ratio': {'mean': 0.68, 'std': 0.02, 'trend': 0.001, 'source': 'derived'},
    'I_GDP_ratio': {'mean': 0.18, 'std': 0.02, 'trend': 0.0, 'source': 'derived'},
    'G_GDP_ratio': {'mean': 0.20, 'std': 0.02, 'trend': -0.001, 'source': 'derived'},
    'K_Y_ratio': {'mean': 3.0, 'std': 0.3, 'trend': 0.0, 'source': 'BEA:K1NTOTL1ES000'},
    'debt_GDP': {'mean': 0.60, 'std': 0.20, 'trend': 0.01, 'source': 'FRED:GFDEGDQ188S'},
    'M2_GDP': {'mean': 0.55, 'std': 0.10, 'trend': 0.005, 'source': 'FRED:M2SL'},
    'trade_balance_GDP': {'mean': -0.03, 'std': 0.02, 'trend': -0.001, 'source': 'FRED:NETEXP'},
    'gini_income': {'mean': 0.40, 'std': 0.03, 'trend': 0.002, 'source': 'Census'},
    'population_growth': {'mean': 0.01, 'std': 0.003, 'trend': -0.001, 'source': 'FRED:POPTHM'},
}


def resolve_data_dir(project_root: Path, data_dir=None) -> Path:
    """Directory searched for observed calibration CSVs.

    Resolution order, matching the other shared data loaders:
      1. an explicit ``data_dir`` argument,
      2. the ``DATA_ROOT`` environment variable (see .env.example),
      3. the repo-relative ``Inputs/Data`` tree.
    """
    if data_dir is not None:
        return Path(data_dir)
    root = os.environ.get('DATA_ROOT')
    if root:
        return Path(root)
    return Path(project_root) / 'Inputs' / 'Data'


def stable_seed(name: str) -> int:
    """Deterministic 31-bit seed for a series name.

    Python's built-in hash() is salted per process (PYTHONHASHSEED), so seeding
    with it produces different "synthetic" numbers on every run. Use a stable
    digest instead, so at least a synthetic run is reproducible.
    """
    digest = hashlib.sha256(name.encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'big') % 2**31


def generate_synthetic(name: str, props: Dict, T: int = 250) -> pd.Series:
    """Fabricate a quarterly series with the requested statistical properties.

    The result is NOT data. It is a placeholder so that downstream code has
    something of the right shape to run against.
    """
    rng = np.random.default_rng(stable_seed(name))
    trend = np.arange(T) * props['trend'] / 4
    noise = rng.standard_normal(T) * props['std'] * 0.1
    # AR(1) structure
    ar1 = np.zeros(T)
    for t in range(1, T):
        ar1[t] = 0.95 * ar1[t-1] + noise[t]
    series = props['mean'] + trend + ar1
    dates = pd.date_range('1960-01-01', periods=T, freq='QE')
    return pd.Series(series, index=dates, name=name)


def _write_provenance(out_dir: Path, provenance: Dict[str, Dict]) -> Path:
    """Write the per-series provenance sidecar."""
    rows = [{'series': name, **meta} for name, meta in provenance.items()]
    path = out_dir / 'calibration_targets_provenance.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _provenance_header(provenance: Dict[str, Dict]) -> str:
    """'#'-prefixed header stamped on top of calibration_targets.csv."""
    synthetic = sorted(n for n, m in provenance.items() if m['data_kind'] == SYNTHETIC)
    lines = [
        "# Generated by L01_load_calibration_targets.py",
        "# {} of {} series are SYNTHETIC (fabricated placeholders, not observations).".format(
            len(synthetic), len(provenance)),
    ]
    if synthetic:
        lines.append("# synthetic series: " + ", ".join(synthetic))
    lines.append("# Per-series provenance: calibration_targets_provenance.csv")
    return "\n".join(lines) + "\n"


def load_targets(project_root: Path = None, data_dir=None) -> pd.DataFrame:
    """Load calibration targets from the local data store, or fabricate them.

    ``data_dir`` overrides where observed CSVs are looked for; by default it is
    resolved by :func:`resolve_data_dir` (DATA_ROOT, else Inputs/Data).

    Returns the target DataFrame. Provenance (which series are observed and
    which are fabricated) is written to calibration_targets_provenance.csv and
    stamped into the header of calibration_targets.csv; it is also available on
    the returned frame as ``df.attrs['provenance']``.
    """
    if project_root is None:
        # <root>/Technical/replication/scripts/<phase>/<this file>
        project_root = Path(__file__).parents[4]

    registry_path = project_root / 'Technical' / 'series_registry.json'
    store_dir = resolve_data_dir(project_root, data_dir)

    # Read registry
    targets = DEFAULT_TARGETS.copy()
    if registry_path.exists():
        with open(registry_path) as f:
            registry = json.load(f)
        if isinstance(registry, dict) and 'series' in registry:
            series_data = registry['series']
            if isinstance(series_data, dict):
                for key, val in series_data.items():
                    if isinstance(val, dict) and val.get('name') in targets:
                        targets[val['name']].update(val)
            elif isinstance(series_data, list):
                for s in series_data:
                    if isinstance(s, dict) and s.get('name') in targets:
                        targets[s['name']].update(s)

    # Build DataFrame
    all_series = {}
    provenance: Dict[str, Dict] = {}
    for name, props in targets.items():
        # Try loading observed data first
        loaded = False
        if store_dir.exists():
            for csv_file in store_dir.rglob('*.csv'):
                try:
                    df = pd.read_csv(csv_file, nrows=5)
                    if name.lower() in [c.lower() for c in df.columns]:
                        full_df = pd.read_csv(csv_file, parse_dates=[0], index_col=0)
                        matching_col = [c for c in full_df.columns if c.lower() == name.lower()]
                        if matching_col:
                            all_series[name] = full_df[matching_col[0]]
                            provenance[name] = {
                                'data_kind': OBSERVED,
                                'source': props.get('source', 'unknown'),
                                'origin': csv_file.name,
                            }
                            loaded = True
                            break
                except Exception:
                    continue

        if not loaded:
            all_series[name] = generate_synthetic(name, props)
            provenance[name] = {
                'data_kind': SYNTHETIC,
                'source': SYNTHETIC_SOURCE,
                'origin': 'generate_synthetic()',
                # what the series would have been sourced from, had data been present
                'intended_source': props.get('source', 'unknown'),
            }

    n_synth = sum(1 for m in provenance.values() if m['data_kind'] == SYNTHETIC)
    if n_synth:
        warnings.warn(
            "L01: {} of {} calibration series are SYNTHETIC placeholders "
            "(no matching data found under {}). Anything built from them is "
            "not empirical.".format(n_synth, len(provenance), store_dir),
            stacklevel=2,
        )

    result = pd.DataFrame(all_series)
    result.attrs['provenance'] = provenance

    # Save
    out_dir = project_root / 'Technical' / 'replication' / 'data' / 'raw-data'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'calibration_targets.csv'
    with open(out_path, 'w', encoding='utf-8', newline='') as fh:
        fh.write(_provenance_header(provenance))
        result.to_csv(fh)
    _write_provenance(out_dir, provenance)
    return result


def read_provenance(raw_dir) -> Dict[str, str]:
    """Read {series: data_kind} from the provenance sidecar, if present."""
    path = Path(raw_dir) / 'calibration_targets_provenance.csv'
    if not path.exists():
        return {}
    prov = pd.read_csv(path)
    if 'series' not in prov.columns or 'data_kind' not in prov.columns:
        return {}
    return dict(zip(prov['series'], prov['data_kind']))


if __name__ == "__main__":
    df = load_targets()
    prov = df.attrs.get('provenance', {})
    n_synth = sum(1 for m in prov.values() if m['data_kind'] == SYNTHETIC)
    print(f"Loaded {len(df.columns)} calibration series, {len(df)} observations each")
    if n_synth:
        print(f"!! {n_synth}/{len(prov)} series are SYNTHETIC placeholders, not observations.")
        print("!! Nothing built from them may be reported as empirical.")
    print(df.describe().round(2))
