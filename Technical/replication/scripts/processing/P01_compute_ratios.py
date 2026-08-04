"""
P01: Compute Derived Calibration Ratios
=========================================

Reads raw calibration targets and computes derived ratios:
  C/GDP, I/GDP, G/GDP, profit share, wage share,
  K/Y ratio, debt/GDP, average growth/inflation/unemployment.

Carries L01's per-series provenance forward: each summary row records a
``data_kind`` of ``observed`` (every input series was loaded from data),
``synthetic`` (at least one input was a fabricated placeholder) or
``unknown`` (no provenance sidecar was found).

Output: data/raw-data/calibration_summary.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

OBSERVED = 'observed'
SYNTHETIC = 'synthetic'
UNKNOWN = 'unknown'


def _read_provenance(raw_dir: Path) -> dict:
    """Read {series: data_kind} written by L01, if present."""
    path = raw_dir / 'calibration_targets_provenance.csv'
    if not path.exists():
        return {}
    prov = pd.read_csv(path)
    if 'series' not in prov.columns or 'data_kind' not in prov.columns:
        return {}
    return dict(zip(prov['series'], prov['data_kind']))


def _kind_of(provenance: dict, *inputs: str) -> str:
    """Worst-case data_kind across the input series used for a summary row."""
    if not provenance:
        return UNKNOWN
    kinds = [provenance.get(name, UNKNOWN) for name in inputs]
    if any(k == SYNTHETIC for k in kinds):
        return SYNTHETIC
    if any(k == UNKNOWN for k in kinds):
        return UNKNOWN
    return OBSERVED


def compute_ratios(project_root: Path = None) -> pd.DataFrame:
    """Compute derived calibration ratios from raw targets."""
    if project_root is None:
        # <root>/Technical/replication/scripts/<phase>/<this file>
        project_root = Path(__file__).parents[4]

    raw_dir = project_root / 'Technical' / 'replication' / 'data' / 'raw-data'
    raw_path = raw_dir / 'calibration_targets.csv'
    if not raw_path.exists():
        raise FileNotFoundError(f"Run L01 first: {raw_path}")

    # comment='#' skips the provenance header L01 stamps on the file.
    df = pd.read_csv(raw_path, index_col=0, parse_dates=True, comment='#')
    provenance = _read_provenance(raw_dir)

    summary = {}
    kinds = {}

    def record(key, value, *inputs):
        summary[key] = value
        kinds[key] = _kind_of(provenance, *inputs)

    # Expenditure ratios
    if 'C_GDP_ratio' in df.columns:
        record('C_GDP_ratio', df['C_GDP_ratio'].mean(), 'C_GDP_ratio')
    elif 'consumption' in df.columns and 'GDP_real' in df.columns:
        record('C_GDP_ratio', (df['consumption'] / df['GDP_real']).mean(),
               'consumption', 'GDP_real')

    if 'I_GDP_ratio' in df.columns:
        record('I_GDP_ratio', df['I_GDP_ratio'].mean(), 'I_GDP_ratio')
    elif 'investment' in df.columns and 'GDP_real' in df.columns:
        record('I_GDP_ratio', (df['investment'] / df['GDP_real']).mean(),
               'investment', 'GDP_real')

    if 'G_GDP_ratio' in df.columns:
        record('G_GDP_ratio', df['G_GDP_ratio'].mean(), 'G_GDP_ratio')
    elif 'govt_spending' in df.columns and 'GDP_real' in df.columns:
        record('G_GDP_ratio', (df['govt_spending'] / df['GDP_real']).mean(),
               'govt_spending', 'GDP_real')

    # Distribution
    if 'profit_share' in df.columns:
        record('profit_share', df['profit_share'].mean(), 'profit_share')
    if 'labour_share' in df.columns:
        record('wage_share', df['labour_share'].mean(), 'labour_share')

    # Capital
    if 'K_Y_ratio' in df.columns:
        record('K_Y_ratio', df['K_Y_ratio'].mean(), 'K_Y_ratio')
    if 'debt_GDP' in df.columns:
        record('debt_GDP', df['debt_GDP'].mean(), 'debt_GDP')

    # Averages
    if 'GDP_real' in df.columns:
        growth = df['GDP_real'].pct_change(4).dropna()
        record('avg_growth', growth.mean(), 'GDP_real')
    if 'inflation_cpi' in df.columns:
        record('avg_inflation', df['inflation_cpi'].mean(), 'inflation_cpi')
    if 'unemployment' in df.columns:
        record('avg_unemployment', df['unemployment'].mean(), 'unemployment')
    if 'fed_funds' in df.columns:
        record('avg_interest_rate', df['fed_funds'].mean(), 'fed_funds')

    result = pd.DataFrame({
        'value': pd.Series(summary, dtype=float),
        'data_kind': pd.Series(kinds, dtype=object),
    })

    # Save
    out_path = raw_dir / 'calibration_summary.csv'
    result.to_csv(out_path)
    return result


if __name__ == "__main__":
    summary = compute_ratios()
    print("Calibration Summary:")
    print(summary.round(4))
    n_synth = int((summary['data_kind'] == SYNTHETIC).sum())
    if n_synth:
        print(f"\n!! {n_synth}/{len(summary)} rows derive from SYNTHETIC placeholder "
              f"series and are not empirical estimates.")
