"""
V01: Validate Calibration Targets
====================================

Cross-checks computed ratios against published US macro benchmarks.
Flags deviations > 10% from expected ranges.
Checks internal consistency (expenditure shares sum to ~1, etc.).

Honesty contract
----------------
A benchmark check is only a check if the number under test came from data.
L01 fabricates placeholder series when no local data store is present, and
P01 carries that flag forward as ``data_kind``. This script therefore:

  * never reports ``passed=True`` for a row whose input was synthetic or of
    unknown provenance - such rows get ``status='NOT_VALIDATED'``;
  * never labels a fabricated row with a statistical agency in ``source``
    (it reports the synthetic marker instead, keeping the benchmark's own
    provenance in ``benchmark_source``);
  * reports the counts separately, so "10 of 12 passed" cannot be produced
    by noise.

Output: data/raw-data/validation_report.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict


OBSERVED = 'observed'
SYNTHETIC = 'synthetic'
UNKNOWN = 'unknown'

SYNTHETIC_SOURCE = 'SYNTHETIC (fabricated placeholder - no empirical data loaded)'
UNKNOWN_SOURCE = 'UNKNOWN PROVENANCE (no L01 provenance sidecar found)'

STATUS_PASS = 'PASS'
STATUS_FAIL = 'FAIL'
STATUS_NOT_VALIDATED = 'NOT_VALIDATED'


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


def _kind(summary: pd.DataFrame, *names: str) -> str:
    """Worst-case data_kind across the named summary rows."""
    if 'data_kind' not in summary.columns:
        return UNKNOWN
    kinds = [str(summary.loc[n, 'data_kind']) if n in summary.index else UNKNOWN
             for n in names]
    if any(k == SYNTHETIC for k in kinds):
        return SYNTHETIC
    if any(k not in (OBSERVED, SYNTHETIC) for k in kinds):
        return UNKNOWN
    return OBSERVED


def _source_for(data_kind: str, benchmark_source: str) -> str:
    """The source string actually emitted for a row."""
    if data_kind == SYNTHETIC:
        return SYNTHETIC_SOURCE
    if data_kind == UNKNOWN:
        return UNKNOWN_SOURCE
    return benchmark_source


def _verdict(data_kind: str, in_range: bool):
    """(passed, status) - fabricated or unprovenanced input never passes."""
    if data_kind != OBSERVED:
        return False, STATUS_NOT_VALIDATED
    return bool(in_range), (STATUS_PASS if in_range else STATUS_FAIL)


def validate_targets(project_root: Path = None) -> pd.DataFrame:
    """Validate calibration summary against published benchmarks."""
    if project_root is None:
        # <root>/Technical/replication/scripts/<phase>/<this file>
        project_root = Path(__file__).parents[4]

    summary_path = (project_root / 'Technical' / 'replication' / 'data' / 'raw-data'
                    / 'calibration_summary.csv')
    if not summary_path.exists():
        raise FileNotFoundError(f"Run P01 first: {summary_path}")

    summary = pd.read_csv(summary_path, index_col=0)

    results = []
    for name, bench in BENCHMARKS.items():
        data_kind = _kind(summary, name)
        if name in summary.index:
            val = summary.loc[name, 'value']
            lo, hi = bench['range']
            in_range = bool(lo <= val <= hi)
            pct_dev = abs(val - bench['expected']) / max(abs(bench['expected']), 1e-10) * 100
        else:
            val, pct_dev = np.nan, np.nan
            lo, hi = bench['range']
            in_range = False
            data_kind = UNKNOWN
        passed, status = _verdict(data_kind, in_range)
        results.append({
            'series': name,
            'value': val,
            'expected': bench['expected'],
            'range_lo': lo,
            'range_hi': hi,
            'in_range': in_range,
            'pct_deviation': pct_dev,
            'data_kind': data_kind,
            'passed': passed,
            'status': status,
            'source': _source_for(data_kind, bench['source']),
            'benchmark_source': bench['source'],
        })

    # Internal consistency checks
    if all(k in summary.index for k in ('C_GDP_ratio', 'I_GDP_ratio', 'G_GDP_ratio')):
        total = (summary.loc['C_GDP_ratio', 'value'] + summary.loc['I_GDP_ratio', 'value']
                 + summary.loc['G_GDP_ratio', 'value'])
        data_kind = _kind(summary, 'C_GDP_ratio', 'I_GDP_ratio', 'G_GDP_ratio')
        in_range = bool(0.90 <= total <= 1.10)
        passed, status = _verdict(data_kind, in_range)
        results.append({
            'series': 'CONSISTENCY_expenditure_shares',
            'value': total, 'expected': 1.0,
            'range_lo': 0.90, 'range_hi': 1.10,
            'in_range': in_range,
            'pct_deviation': abs(total - 1.0) * 100,
            'data_kind': data_kind,
            'passed': passed,
            'status': status,
            'source': _source_for(data_kind, 'internal'),
            'benchmark_source': 'internal',
        })

    if all(k in summary.index for k in ('profit_share', 'wage_share')):
        total = summary.loc['profit_share', 'value'] + summary.loc['wage_share', 'value']
        data_kind = _kind(summary, 'profit_share', 'wage_share')
        in_range = bool(0.95 <= total <= 1.05)
        passed, status = _verdict(data_kind, in_range)
        results.append({
            'series': 'CONSISTENCY_factor_shares',
            'value': total, 'expected': 1.0,
            'range_lo': 0.95, 'range_hi': 1.05,
            'in_range': in_range,
            'pct_deviation': abs(total - 1.0) * 100,
            'data_kind': data_kind,
            'passed': passed,
            'status': status,
            'source': _source_for(data_kind, 'internal'),
            'benchmark_source': 'internal',
        })

    report = pd.DataFrame(results)

    out_path = summary_path.parent / 'validation_report.csv'
    report.to_csv(out_path, index=False)
    return report


if __name__ == "__main__":
    report = validate_targets()
    print("Validation Report:")
    print(report[['series', 'value', 'expected', 'data_kind', 'status']].to_string(index=False))

    n_total = len(report)
    n_validated = int((report['data_kind'] == OBSERVED).sum())
    n_pass = int(report['passed'].sum())
    n_not_validated = n_total - n_validated

    print(f"\n{n_pass}/{n_validated} validated checks passed "
          f"({n_not_validated}/{n_total} could not be validated).")
    if n_not_validated:
        print("!! Rows marked NOT_VALIDATED were computed from synthetic placeholder")
        print("!! or unprovenanced input. They are not evidence of anything. Provide a")
        print("!! local data store (see .env.example, DATA_ROOT) to validate for real.")
