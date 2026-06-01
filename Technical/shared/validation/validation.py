"""
Cross-Model Validation Utilities
==================================

Data-aware validation wrappers around the ModelValidator framework.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional


def validate_irfs(model: Any, expected_signs: Dict[str, str], shock_size: float = 0.25,
                  periods: int = 20, horizon: int = 4) -> Dict[str, bool]:
    """Check that IRFs have correct sign at given horizon.

    expected_signs: {'y': '-', 'pi': '-', 'r': '+'} means
      y should be negative, pi negative, r positive after shock.
    """
    if hasattr(model, 'impulse_responses'):
        irf = model.impulse_responses(periods=periods, shock_size=shock_size)
    elif hasattr(model, 'impulse_response'):
        irf = model.impulse_response(periods=periods, shock_size=shock_size)
    else:
        irf = model.solve(periods=periods, shock_size=shock_size)

    results = {}
    for var, sign in expected_signs.items():
        if var not in irf.columns:
            results[var] = False
            continue
        val = irf[var].iloc[min(horizon, len(irf) - 1)]
        if sign == '+':
            results[var] = val > 0
        elif sign == '-':
            results[var] = val < 0
        else:
            results[var] = True
    return results


def validate_moments(model: Any, targets: Dict[str, float],
                     tolerance: float = 0.2) -> Dict[str, Dict[str, float]]:
    """Compare model moments (mean, std) to empirical targets.

    targets: {'Y_mean': 100, 'C_Y_ratio': 0.68, ...}
    tolerance: fraction of target (0.2 = within 20%)
    """
    if model.results is None:
        model.solve()
    r = model.results

    results = {}
    for name, target in targets.items():
        parts = name.rsplit('_', 1)
        if len(parts) == 2 and parts[1] in ('mean', 'std', 'ratio'):
            var, stat = parts
            if stat == 'mean' and var in r.columns:
                val = r[var].iloc[-50:].mean()
            elif stat == 'std' and var in r.columns:
                val = r[var].iloc[-50:].std()
            elif stat == 'ratio':
                # e.g., C_Y_ratio -> C.mean() / Y.mean()
                subparts = var.split('_')
                if len(subparts) == 2 and subparts[0] in r.columns and subparts[1] in r.columns:
                    val = r[subparts[0]].iloc[-50:].mean() / max(r[subparts[1]].iloc[-50:].mean(), 1e-10)
                else:
                    val = np.nan
            else:
                val = np.nan
        else:
            if name in r.columns:
                val = r[name].iloc[-1]
            else:
                val = np.nan

        if np.isnan(val) or np.isnan(target):
            passed = False
            pct_dev = np.nan
        else:
            pct_dev = abs(val - target) / max(abs(target), 1e-10)
            passed = pct_dev < tolerance

        results[name] = {'model': val, 'target': target, 'pct_dev': pct_dev, 'passed': passed}

    return results
