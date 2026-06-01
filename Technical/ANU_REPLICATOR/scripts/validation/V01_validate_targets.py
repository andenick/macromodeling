"""
V01: Validate Calibration Targets
====================================

Cross-checks computed ratios against published US macro benchmarks.
Flags deviations > 10% from expected ranges.
Checks internal consistency (expenditure shares sum to ~1, etc.).

Output: data/raw-data/validation_report.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict


BENCHMARKS = {
    'C_GDP_ratio': {'expected': 0.68, 'range': (0.60, 0.75), 'source': 'BEA NIPA'},
    'I_GDP_ratio': {'expected': 0.18, 'range': (0.14, 0.22), 'source': 'BEA NIPA'},
    'G_GDP_ratio': {'expected': 0.20, 'range': (0.16, 0.24), 'source': 'BEA NIPA'},
    'profit_share': {'expected': 0.37, 'range': (0.30, 0.45), 'source': 'BEA'},
    'wage_share': {'expected': 0.63, 'range': (0.55, 0.70), 'source': 'BEA'},
    'K_Y_ratio': {'expected': 3.0, 'range': (2.5, 3.5), 'source': 'BEA Fixed Assets'},
    'debt_GDP': {'expected': 0.60, 'range': (0.30, 1.30), 'source': 'FRED'},
    'avg_inflation': {'expected': 3.0, 'range': (1.0, 8.0), 'source': 'BLS CPI'},
    'avg_unemployment': {'expected': 5.5, 'range': (3.0, 10.0), 'source': 'BLS'},
    'avg_interest_rate': {'expected': 4.5, 'range': (0.0, 15.0), 'source': 'FRED FFR'},
}


def validate_targets(project_root: Path = None) -> pd.DataFrame:
    """Validate calibration summary against published benchmarks."""
    if project_root is None:
        project_root = Path(__file__).parents[3]

    summary_path = project_root / 'Technical' / 'ANU_REPLICATOR' / 'data' / 'raw-data' / 'calibration_summary.csv'
    if not summary_path.exists():
        raise FileNotFoundError(f"Run P01 first: {summary_path}")

    summary = pd.read_csv(summary_path, index_col=0)

    results = []
    for name, bench in BENCHMARKS.items():
        if name in summary.index:
            val = summary.loc[name, 'value']
            lo, hi = bench['range']
            in_range = lo <= val <= hi
            pct_dev = abs(val - bench['expected']) / max(abs(bench['expected']), 1e-10) * 100
            results.append({
                'series': name,
                'value': val,
                'expected': bench['expected'],
                'range_lo': lo,
                'range_hi': hi,
                'in_range': in_range,
                'pct_deviation': pct_dev,
                'passed': in_range,
                'source': bench['source'],
            })
        else:
            results.append({
                'series': name, 'value': np.nan, 'expected': bench['expected'],
                'range_lo': bench['range'][0], 'range_hi': bench['range'][1],
                'in_range': False, 'pct_deviation': np.nan, 'passed': False,
                'source': bench['source'],
            })

    # Internal consistency checks
    if 'C_GDP_ratio' in summary.index and 'I_GDP_ratio' in summary.index and 'G_GDP_ratio' in summary.index:
        total = summary.loc['C_GDP_ratio', 'value'] + summary.loc['I_GDP_ratio', 'value'] + summary.loc['G_GDP_ratio', 'value']
        results.append({
            'series': 'CONSISTENCY_expenditure_shares',
            'value': total, 'expected': 1.0,
            'range_lo': 0.90, 'range_hi': 1.10,
            'in_range': 0.90 <= total <= 1.10,
            'pct_deviation': abs(total - 1.0) * 100,
            'passed': 0.90 <= total <= 1.10,
            'source': 'internal',
        })

    if 'profit_share' in summary.index and 'wage_share' in summary.index:
        total = summary.loc['profit_share', 'value'] + summary.loc['wage_share', 'value']
        results.append({
            'series': 'CONSISTENCY_factor_shares',
            'value': total, 'expected': 1.0,
            'range_lo': 0.95, 'range_hi': 1.05,
            'in_range': 0.95 <= total <= 1.05,
            'pct_deviation': abs(total - 1.0) * 100,
            'passed': 0.95 <= total <= 1.05,
            'source': 'internal',
        })

    report = pd.DataFrame(results)

    out_path = summary_path.parent / 'validation_report.csv'
    report.to_csv(out_path, index=False)
    return report


if __name__ == "__main__":
    report = validate_targets()
    print("Validation Report:")
    print(report[['series', 'value', 'expected', 'passed']].to_string(index=False))
    n_pass = report['passed'].sum()
    print(f"\n{n_pass}/{len(report)} checks passed")
