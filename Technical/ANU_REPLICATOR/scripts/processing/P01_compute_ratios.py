"""
P01: Compute Derived Calibration Ratios
=========================================

Reads raw calibration targets and computes derived ratios:
  C/GDP, I/GDP, G/GDP, profit share, wage share,
  K/Y ratio, debt/GDP, average growth/inflation/unemployment.

Output: data/raw-data/calibration_summary.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path


def compute_ratios(project_root: Path = None) -> pd.DataFrame:
    """Compute derived calibration ratios from raw targets."""
    if project_root is None:
        project_root = Path(__file__).parents[3]

    raw_path = project_root / 'Technical' / 'ANU_REPLICATOR' / 'data' / 'raw-data' / 'calibration_targets.csv'
    if not raw_path.exists():
        raise FileNotFoundError(f"Run L01 first: {raw_path}")

    df = pd.read_csv(raw_path, index_col=0, parse_dates=True)

    summary = {}

    # Expenditure ratios
    if 'C_GDP_ratio' in df.columns:
        summary['C_GDP_ratio'] = df['C_GDP_ratio'].mean()
    elif 'consumption' in df.columns and 'GDP_real' in df.columns:
        summary['C_GDP_ratio'] = (df['consumption'] / df['GDP_real']).mean()

    if 'I_GDP_ratio' in df.columns:
        summary['I_GDP_ratio'] = df['I_GDP_ratio'].mean()
    elif 'investment' in df.columns and 'GDP_real' in df.columns:
        summary['I_GDP_ratio'] = (df['investment'] / df['GDP_real']).mean()

    if 'G_GDP_ratio' in df.columns:
        summary['G_GDP_ratio'] = df['G_GDP_ratio'].mean()
    elif 'govt_spending' in df.columns and 'GDP_real' in df.columns:
        summary['G_GDP_ratio'] = (df['govt_spending'] / df['GDP_real']).mean()

    # Distribution
    if 'profit_share' in df.columns:
        summary['profit_share'] = df['profit_share'].mean()
    if 'labour_share' in df.columns:
        summary['wage_share'] = df['labour_share'].mean()

    # Capital
    if 'K_Y_ratio' in df.columns:
        summary['K_Y_ratio'] = df['K_Y_ratio'].mean()
    if 'debt_GDP' in df.columns:
        summary['debt_GDP'] = df['debt_GDP'].mean()

    # Averages
    if 'GDP_real' in df.columns:
        growth = df['GDP_real'].pct_change(4).dropna()
        summary['avg_growth'] = growth.mean()
    if 'inflation_cpi' in df.columns:
        summary['avg_inflation'] = df['inflation_cpi'].mean()
    if 'unemployment' in df.columns:
        summary['avg_unemployment'] = df['unemployment'].mean()
    if 'fed_funds' in df.columns:
        summary['avg_interest_rate'] = df['fed_funds'].mean()

    result = pd.DataFrame([summary]).T
    result.columns = ['value']

    # Save
    out_path = raw_path.parent / 'calibration_summary.csv'
    result.to_csv(out_path)
    return result


if __name__ == "__main__":
    summary = compute_ratios()
    print("Calibration Summary:")
    print(summary.round(4))
