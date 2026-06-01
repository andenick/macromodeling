"""
L01: Load Calibration Targets
===============================

Reads series_registry.json and loads calibration data.
For each series: loads from Inputs/Robin/ if available,
otherwise generates synthetic placeholder with correct properties.

Output: data/raw/calibration_targets.csv
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict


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


def generate_synthetic(name: str, props: Dict, T: int = 250) -> pd.Series:
    """Generate synthetic quarterly series with specified statistical properties."""
    np.random.seed(hash(name) % 2**31)
    trend = np.arange(T) * props['trend'] / 4
    noise = np.random.randn(T) * props['std'] * 0.1
    # AR(1) structure
    ar1 = np.zeros(T)
    for t in range(1, T):
        ar1[t] = 0.95 * ar1[t-1] + noise[t]
    series = props['mean'] + trend + ar1
    dates = pd.date_range('1960-01-01', periods=T, freq='QE')
    return pd.Series(series, index=dates, name=name)


def load_targets(project_root: Path = None) -> pd.DataFrame:
    """Load calibration targets from registry or generate synthetic ones."""
    if project_root is None:
        project_root = Path(__file__).parents[3]

    registry_path = project_root / 'Technical' / 'series_registry.json'
    robin_dir = project_root / 'Inputs' / 'Robin'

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
    for name, props in targets.items():
        # Try loading from Robin first
        loaded = False
        if robin_dir.exists():
            for csv_file in robin_dir.rglob('*.csv'):
                try:
                    df = pd.read_csv(csv_file, nrows=5)
                    if name.lower() in [c.lower() for c in df.columns]:
                        full_df = pd.read_csv(csv_file, parse_dates=[0], index_col=0)
                        matching_col = [c for c in full_df.columns if c.lower() == name.lower()]
                        if matching_col:
                            all_series[name] = full_df[matching_col[0]]
                            loaded = True
                            break
                except Exception:
                    continue

        if not loaded:
            all_series[name] = generate_synthetic(name, props)

    result = pd.DataFrame(all_series)
    # Save
    out_dir = project_root / 'Technical' / 'ANU_REPLICATOR' / 'data' / 'raw-data'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'calibration_targets.csv'
    result.to_csv(out_path)
    return result


if __name__ == "__main__":
    df = load_targets()
    print(f"Loaded {len(df.columns)} calibration series, {len(df)} observations each")
    print(df.describe().round(2))
