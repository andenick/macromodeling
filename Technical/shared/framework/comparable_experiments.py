"""
Comparable Cross-Tradition Experiment Runner
================================================

Applies economically equivalent shocks across traditions using
tradition-specific calibration and standardized response metrics.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import warnings

try:
    from .concept_map import normalize_response, VARIABLE_TRANSLATIONS
    from .calibration_profiles import CalibrationProfile, US_PROFILES, CALIBRATORS
except ImportError:
    from concept_map import normalize_response, VARIABLE_TRANSLATIONS
    from calibration_profiles import CalibrationProfile, US_PROFILES, CALIBRATORS


SHOCK_PROTOCOLS = {
    'fiscal_1pct': {
        'description': 'Government spending +1% of baseline GDP',
        'SFC': {'param': 'G', 'method': 'multiply', 'factor': 1.01},
        'NK': {'param': 'G', 'method': 'multiply', 'factor': 1.01},
        'Kaleckian': {'param': 'g_0', 'method': 'add', 'amount': 0.002},
        'RBC': None,
        'DSGE': None,
        'OG': None,
    },
    'monetary_25bp': {
        'description': 'Interest rate +25 basis points',
        'SFC': {'param': 'r', 'method': 'add', 'amount': 0.0025},
        'DSGE': {'param': 'shock_size', 'method': 'solve_kwarg', 'value': 0.25},
        'Kaleckian': {'param': 'i_rate', 'method': 'add', 'amount': 0.0025},
        'NK': None,
        'RBC': None,
        'OG': None,
    },
    'distribution_1pp': {
        'description': 'Profit share +1 percentage point',
        'Kaleckian': {'param': 'h', 'method': 'add', 'amount': 0.01},
        'RBC': {'param': 'alpha', 'method': 'add', 'amount': 0.01},
        'SFC': None,
        'DSGE': None,
        'NK': None,
        'OG': None,
    },
    'productivity_1pct': {
        'description': 'Total factor productivity +1%',
        'RBC': {'param': 'sigma_eps', 'method': 'solve_kwarg_override'},
        'SFC': None,
        'DSGE': None,
        'Kaleckian': None,
        'OG': None,
    },
}


@dataclass
class ExperimentResult:
    """Standardized result from a comparable experiment."""
    model: str
    tradition: str
    shock_type: str
    era: str
    impact: float = 0.0
    peak: float = 0.0
    long_run: float = 0.0
    cumulative: float = 0.0
    half_life: int = 0
    persistence: float = 0.0
    inflation_response: float = 0.0
    employment_response: float = 0.0
    distribution_response: float = 0.0


def _apply_shock(model_class, base_params: Dict, shock_spec: Dict) -> Any:
    """Create a shocked version of a model."""
    shocked_params = base_params.copy()
    method = shock_spec.get('method', 'add')

    if method == 'multiply':
        p = shock_spec['param']
        if p in shocked_params:
            shocked_params[p] = shocked_params[p] * shock_spec['factor']
        else:
            return None
    elif method == 'add':
        p = shock_spec['param']
        if p in shocked_params:
            shocked_params[p] = shocked_params[p] + shock_spec['amount']
        else:
            return None
    elif method == 'solve_kwarg':
        pass

    try:
        return model_class(**shocked_params)
    except Exception:
        return None


def _compute_metrics(r_base: pd.DataFrame, r_shock: pd.DataFrame,
                      output_map: Dict, output_type: str = 'nominal_level') -> Dict:
    """Compute 9 standardized response metrics."""
    out_var = output_map.get('output')
    if out_var is None or out_var not in r_base.columns:
        for candidate in ['Y', 'y', 'Yk', 'GDP', 'u', 'x']:
            if candidate in r_base.columns:
                out_var = candidate
                break
    if out_var is None:
        return {}

    T = min(len(r_base), len(r_shock))
    base = r_base[out_var].values[:T]
    shock = r_shock[out_var].values[:T]

    response = np.array([normalize_response(base[t], shock[t], output_type) for t in range(T)])
    valid = response[np.isfinite(response)]
    if len(valid) < 3:
        return {}

    impact = valid[1] if len(valid) > 1 else 0
    peak = valid[np.argmax(np.abs(valid))]
    long_run = valid[-1]
    cumulative = np.sum(valid)

    peak_abs = np.max(np.abs(valid))
    half = peak_abs / 2
    half_life = T
    for t in range(np.argmax(np.abs(valid)), len(valid)):
        if abs(valid[t]) < half:
            half_life = t
            break

    persistence = valid[min(20, len(valid)-1)] / max(abs(valid[1]), 1e-10) if len(valid) > 1 else 0

    result = {
        'impact': impact, 'peak': peak, 'long_run': long_run,
        'cumulative': cumulative, 'half_life': half_life, 'persistence': persistence,
    }

    # Inflation response
    pi_var = output_map.get('inflation')
    if pi_var and pi_var in r_base.columns and pi_var in r_shock.columns:
        result['inflation_response'] = (r_shock[pi_var].iloc[min(4, T-1)] -
                                         r_base[pi_var].iloc[min(4, T-1)]) * 100

    # Employment response
    emp_var = output_map.get('employment')
    if emp_var and emp_var in r_base.columns and emp_var in r_shock.columns:
        base_e = r_base[emp_var].iloc[min(4, T-1)]
        shock_e = r_shock[emp_var].iloc[min(4, T-1)]
        if abs(base_e) > 1e-10:
            result['employment_response'] = (shock_e - base_e) / abs(base_e) * 100

    return result


def run_comparable_experiment(model_class, tradition: str, shock_type: str,
                                profile: CalibrationProfile, periods: int = 80) -> Optional[ExperimentResult]:
    """Run a single comparable experiment."""
    # Get shock protocol
    protocol = SHOCK_PROTOCOLS.get(shock_type, {})
    shock_spec = protocol.get(tradition)
    if shock_spec is None:
        return None

    # Calibrate to profile
    calibrator = CALIBRATORS.get(tradition)
    if calibrator is None:
        return None

    try:
        params = calibrator(profile)
    except Exception:
        return None

    # Solve baseline
    try:
        model_base = model_class(**params)
        r_base = model_base.solve(periods=periods)
    except Exception:
        return None

    # Apply shock
    shocked = _apply_shock(model_class, params, shock_spec)
    if shocked is None:
        return None

    try:
        r_shock = shocked.solve(periods=periods)
    except Exception:
        return None

    # Get output type
    output_map = getattr(model_class, 'OUTPUT_MAP', {})
    vt = VARIABLE_TRANSLATIONS.get('output', {}).get(tradition, {})
    output_type = vt.get('type', 'nominal_level')

    metrics = _compute_metrics(r_base, r_shock, output_map, output_type)
    if not metrics:
        return None

    return ExperimentResult(
        model=model_class.__name__, tradition=tradition,
        shock_type=shock_type, era=profile.name,
        **{k: metrics.get(k, 0) for k in ['impact', 'peak', 'long_run',
           'cumulative', 'half_life', 'persistence',
           'inflation_response', 'employment_response']},
    )


def run_battery(models: Dict[str, tuple], profiles: Optional[Dict] = None,
                shocks: Optional[List[str]] = None) -> pd.DataFrame:
    """Run full experiment battery.

    models: {name: (model_class, tradition)}
    profiles: {era_name: CalibrationProfile}
    shocks: list of shock types
    """
    if profiles is None:
        profiles = US_PROFILES
    if shocks is None:
        shocks = list(SHOCK_PROTOCOLS.keys())

    results = []
    for era_name, profile in profiles.items():
        for shock in shocks:
            for model_name, (model_class, tradition) in models.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = run_comparable_experiment(
                        model_class, tradition, shock, profile)
                    if result:
                        results.append({
                            'model': model_name, 'tradition': tradition,
                            'shock': shock, 'era': era_name,
                            'impact': result.impact, 'peak': result.peak,
                            'long_run': result.long_run, 'cumulative': result.cumulative,
                            'half_life': result.half_life, 'persistence': result.persistence,
                            'inflation_response': result.inflation_response,
                        })

    return pd.DataFrame(results)


def agreement_matrix(battery_results: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-tradition agreement on sign and magnitude."""
    rows = []
    for shock in battery_results['shock'].unique():
        shock_data = battery_results[battery_results['shock'] == shock]
        traditions = shock_data['tradition'].unique()
        for i, t1 in enumerate(traditions):
            for t2 in traditions[i+1:]:
                d1 = shock_data[shock_data['tradition'] == t1]['long_run'].values
                d2 = shock_data[shock_data['tradition'] == t2]['long_run'].values
                if len(d1) > 0 and len(d2) > 0:
                    sign_agree = np.sign(np.mean(d1)) == np.sign(np.mean(d2))
                    mag_ratio = abs(np.mean(d1)) / max(abs(np.mean(d2)), 1e-10)
                    mag_agree = 0.5 < mag_ratio < 2.0
                    rows.append({
                        'shock': shock, 'tradition_1': t1, 'tradition_2': t2,
                        'sign_agree': sign_agree, 'magnitude_agree': mag_agree,
                        'mean_1': np.mean(d1), 'mean_2': np.mean(d2),
                    })
    return pd.DataFrame(rows)
