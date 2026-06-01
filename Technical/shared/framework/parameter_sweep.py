"""
Parameter Sweep Engine
========================

Latin Hypercube Sampling across model parameter spaces.
Produces distributions of outcomes, sensitivity indices,
and regime boundary maps.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Type, Callable
from dataclasses import dataclass
import warnings


@dataclass
class ParamRange:
    """Parameter range specification."""
    name: str
    low: float
    high: float
    log_scale: bool = False


def latin_hypercube(param_ranges: List[ParamRange], n_samples: int,
                    seed: int = 42) -> pd.DataFrame:
    """Generate Latin Hypercube Sample across parameter space."""
    rng = np.random.default_rng(seed)
    n_params = len(param_ranges)
    result = np.zeros((n_samples, n_params))

    for j, pr in enumerate(param_ranges):
        cuts = np.linspace(0, 1, n_samples + 1)
        uniform = rng.uniform(cuts[:-1], cuts[1:])
        rng.shuffle(uniform)

        if pr.log_scale:
            result[:, j] = np.exp(np.log(pr.low) + uniform * (np.log(pr.high) - np.log(pr.low)))
        else:
            result[:, j] = pr.low + uniform * (pr.high - pr.low)

    return pd.DataFrame(result, columns=[p.name for p in param_ranges])


# Pre-defined parameter spaces for key models
PARAM_SPACES = {
    'ModelSIM': [
        ParamRange('alpha1', 0.3, 0.9),
        ParamRange('alpha2', 0.05, 0.5),
        ParamRange('theta', 0.10, 0.40),
    ],
    'ModelPC': [
        ParamRange('alpha1', 0.5, 0.95),
        ParamRange('alpha2', 0.05, 0.4),
        ParamRange('theta', 0.10, 0.40),
        ParamRange('r', 0.01, 0.08),
    ],
    'BasicNK': [
        ParamRange('kappa', 0.01, 0.5),
        ParamRange('phi_pi', 1.01, 3.0),
        ParamRange('phi_x', 0.0, 1.0),
        ParamRange('rho_v', 0.1, 0.9),
    ],
    'BasicRBC': [
        ParamRange('alpha', 0.25, 0.45),
        ParamRange('beta', 0.95, 0.999),
        ParamRange('delta', 0.01, 0.10),
        ParamRange('rho', 0.5, 0.99),
    ],
    'BhaduriMarglin': [
        ParamRange('g_0', 0.005, 0.05),
        ParamRange('g_1', 0.01, 0.20),
        ParamRange('g_2', 0.01, 0.20),
        ParamRange('h', 0.15, 0.50),
        ParamRange('s_Pi', 0.5, 1.0),
    ],
    'GoodwinCycle': [
        ParamRange('alpha', 0.005, 0.04),
        ParamRange('beta', 0.005, 0.02),
        ParamRange('sigma', 1.5, 5.0),
        ParamRange('gamma_w', 0.5, 2.0),
    ],
    'SolowGrowth': [
        ParamRange('s', 0.10, 0.40),
        ParamRange('alpha', 0.25, 0.45),
        ParamRange('delta', 0.02, 0.10),
        ParamRange('n', 0.0, 0.03),
        ParamRange('g', 0.0, 0.04),
    ],
    'DiamondOLG': [
        ParamRange('alpha', 0.25, 0.45),
        ParamRange('sigma', 1.0, 4.0),
        ParamRange('n', 0.0, 0.03),
    ],
    'NeoKaleckian': [
        ParamRange('gamma_0', 0.01, 0.05),
        ParamRange('gamma_u', 0.02, 0.15),
        ParamRange('s_Pi', 0.4, 1.0),
        ParamRange('h', 0.20, 0.50),
    ],
    'OpenKaleckian': [
        ParamRange('g_1', 0.01, 0.20),
        ParamRange('g_2', 0.01, 0.20),
        ParamRange('h', 0.15, 0.50),
        ParamRange('m', 0.05, 0.30),
    ],
    'KaldorCycle': [
        ParamRange('alpha', 0.5, 2.0),
        ParamRange('sigma', 0.2, 0.6),
        ParamRange('gamma', 0.2, 1.0),
    ],
    'ConflictInflation': [
        ParamRange('omega_w0', 0.1, 0.4),
        ParamRange('omega_w1', 0.2, 0.8),
        ParamRange('markup', 0.1, 0.5),
    ],
    'ISLMAS': [
        ParamRange('G', 30, 80),
    ],
    'HicksCycle': [
        ParamRange('c', 0.5, 0.9),
        ParamRange('v', 0.5, 3.0),
        ParamRange('G', 50, 200),
    ],
    'CEE2005': [
        ParamRange('h', 0.3, 0.8),
        ParamRange('xi_p', 0.3, 0.9),
        ParamRange('phi_pi', 1.1, 3.0),
        ParamRange('rho_v', 0.1, 0.9),
    ],
    'NKCapital': [
        ParamRange('kappa', 0.01, 0.3),
        ParamRange('phi_pi', 1.1, 3.0),
        ParamRange('rho_v', 0.1, 0.9),
    ],
    'EndogenousMoney': [
        ParamRange('r_cb', 0.01, 0.08),
        ParamRange('alpha1', 0.6, 0.95),
        ParamRange('alpha2', 0.05, 0.3),
        ParamRange('gamma', 0.05, 0.25),
    ],
    'LevySFC3': [
        ParamRange('alpha1', 0.5, 0.9),
        ParamRange('alpha2', 0.05, 0.3),
        ParamRange('theta', 0.15, 0.35),
    ],
    'KPR': [
        ParamRange('alpha', 0.25, 0.45),
        ParamRange('beta', 0.95, 0.999),
        ParamRange('delta', 0.01, 0.10),
    ],
    'ModelSIMEX': [
        ParamRange('alpha1', 0.3, 0.9),
        ParamRange('alpha2', 0.05, 0.5),
        ParamRange('theta', 0.10, 0.40),
    ],
    'ModelBMW': [
        ParamRange('alpha0', 5, 40),
        ParamRange('alpha1', 0.5, 0.95),
        ParamRange('alpha2', 0.05, 0.3),
        ParamRange('delta', 0.05, 0.15),
        ParamRange('gamma', 0.05, 0.30),
    ],
    'ModelBMWK': [
        ParamRange('alpha0', 5, 40),
        ParamRange('alpha1w', 0.5, 0.95),
        ParamRange('alpha1r', 0.3, 0.8),
        ParamRange('alpha2', 0.05, 0.3),
    ],
    'ModelDIS': [
        ParamRange('alpha0', 5, 25),
        ParamRange('alpha1', 0.5, 0.95),
        ParamRange('alpha2', 0.05, 0.3),
        ParamRange('theta', 0.10, 0.35),
        ParamRange('gamma', 0.10, 0.40),
        ParamRange('sigma_T', 0.05, 0.30),
    ],
    'ModelDISINF': [
        ParamRange('alpha1', 0.4, 0.9),
        ParamRange('alpha2', 0.1, 0.5),
        ParamRange('phi', 0.10, 0.50),
        ParamRange('omega_0', 0.3, 0.7),
        ParamRange('omega_3', 0.05, 0.20),
    ],
    'ModelOPEN': [
        ParamRange('alpha1N', 0.4, 0.9),
        ParamRange('alpha2N', 0.1, 0.5),
        ParamRange('muN', 0.05, 0.30),
        ParamRange('thetaN', 0.10, 0.35),
    ],
    'ModelREG': [
        ParamRange('alpha1', 0.4, 0.9),
        ParamRange('alpha2', 0.1, 0.5),
        ParamRange('theta', 0.10, 0.35),
        ParamRange('mu', 0.05, 0.30),
    ],
    'SmetsWouters': [
        ParamRange('crpi', 1.1, 3.0),
        ParamRange('cry', 0.01, 0.50),
        ParamRange('crhoa', 0.5, 0.99),
    ],
    'Supermultiplier': [
        ParamRange('gamma', 0.05, 0.30),
        ParamRange('s', 0.15, 0.40),
        ParamRange('g0', 0.01, 0.05),
    ],
    'SraffaPrices': [],
    'Financialization': [
        ParamRange('gamma_0', 0.01, 0.05),
        ParamRange('gamma_u', 0.02, 0.10),
        ParamRange('gamma_f', 0.1, 0.5),
        ParamRange('sf', 0.3, 0.9),
        ParamRange('h', 0.2, 0.5),
        ParamRange('i_rate', 0.01, 0.10),
        ParamRange('d', 0.1, 1.0),
    ],
}


class ParameterSweep:
    """Sample parameter space and record outcome distributions."""

    def __init__(self, model_class: Type, param_ranges: List[ParamRange],
                 n_samples: int = 500, seed: int = 42):
        self.model_class = model_class
        self.param_ranges = param_ranges
        self.n_samples = n_samples
        self.samples = latin_hypercube(param_ranges, n_samples, seed)
        self.outcomes = None

    def run(self, metric_fn: Optional[Callable] = None,
            periods: int = 100, shock_pct: float = 0.01) -> pd.DataFrame:
        """For each sample: instantiate model, compute metric."""
        if metric_fn is None:
            metric_fn = self._default_metric

        results = []
        for i, row in self.samples.iterrows():
            params = row.to_dict()
            try:
                model = self.model_class(**params)
                metric = metric_fn(model, periods, shock_pct)
                results.append({**params, **metric})
            except Exception:
                results.append({**params, 'multiplier': np.nan, 'ss_output': np.nan})

        self.outcomes = pd.DataFrame(results)
        return self.outcomes

    def _default_metric(self, model, periods: int, shock_pct: float) -> Dict:
        """Default metric: fiscal multiplier + steady-state output."""
        try:
            r = model.solve(periods=periods)
            ss_output = r.iloc[-1].get('Y', r.iloc[-1].get('u', r.iloc[-1].get('GDP', np.nan)))

            if hasattr(model, 'G_value'):
                G_base = model.G_value
                G_shock = G_base * (1 + shock_pct)
                model2 = type(model)(**{**self._get_params(model), 'G': G_shock})
                r2 = model2.solve(periods=periods)
                Y_var = 'Y' if 'Y' in r.columns else ('u' if 'u' in r.columns else None)
                if Y_var:
                    mult = (r2[Y_var].iloc[-1] - r[Y_var].iloc[-1]) / (G_shock - G_base)
                else:
                    mult = np.nan
            else:
                mult = np.nan

            return {'multiplier': mult, 'ss_output': ss_output}
        except Exception:
            return {'multiplier': np.nan, 'ss_output': np.nan}

    def _get_params(self, model) -> dict:
        """Extract constructor params from model."""
        import inspect
        sig = inspect.signature(type(model).__init__)
        args = {}
        for name in sig.parameters:
            if name == 'self':
                continue
            if name in model.parameters:
                args[name] = model.parameters[name]
            elif hasattr(model, f'{name}_value'):
                args[name] = getattr(model, f'{name}_value')
        return args

    def distribution(self, var: str = 'multiplier') -> Dict:
        """Summary statistics of outcome distribution."""
        if self.outcomes is None:
            raise ValueError("Run sweep first")
        vals = self.outcomes[var].dropna()
        if len(vals) == 0:
            return {'count': 0}
        return {
            'count': len(vals),
            'mean': vals.mean(),
            'median': vals.median(),
            'std': vals.std(),
            'p5': vals.quantile(0.05),
            'p25': vals.quantile(0.25),
            'p75': vals.quantile(0.75),
            'p95': vals.quantile(0.95),
            'min': vals.min(),
            'max': vals.max(),
            'skew': vals.skew(),
        }

    def sensitivity(self, outcome_var: str = 'multiplier') -> pd.DataFrame:
        """First-order sensitivity: correlation between each parameter and outcome."""
        if self.outcomes is None:
            raise ValueError("Run sweep first")
        param_names = [p.name for p in self.param_ranges]
        y = self.outcomes[outcome_var].values
        valid = ~np.isnan(y)
        if valid.sum() < 10:
            return pd.DataFrame()

        results = []
        for p_name in param_names:
            x = self.outcomes[p_name].values
            mask = valid & ~np.isnan(x)
            if mask.sum() < 10:
                results.append({'parameter': p_name, 'correlation': np.nan, 'abs_correlation': np.nan})
                continue
            corr = np.corrcoef(x[mask], y[mask])[0, 1]
            results.append({
                'parameter': p_name,
                'correlation': corr,
                'abs_correlation': abs(corr),
            })

        df = pd.DataFrame(results).sort_values('abs_correlation', ascending=False)
        return df

    def regime_boundaries(self, outcome_var: str = 'multiplier',
                          threshold: float = 0.0) -> Dict:
        """Find parameter values that separate positive/negative outcomes."""
        if self.outcomes is None:
            raise ValueError("Run sweep first")
        y = self.outcomes[outcome_var].dropna()
        positive = self.outcomes.loc[y.index][y > threshold]
        negative = self.outcomes.loc[y.index][y <= threshold]

        param_names = [p.name for p in self.param_ranges]
        boundaries = {}
        for p in param_names:
            if len(positive) > 0 and len(negative) > 0:
                boundaries[p] = {
                    'positive_mean': positive[p].mean(),
                    'negative_mean': negative[p].mean(),
                    'separation': positive[p].mean() - negative[p].mean(),
                }
        return boundaries
