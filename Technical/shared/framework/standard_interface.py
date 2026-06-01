"""
Standard Macro Interface
=========================

Maps heterogeneous model outputs to a common set of response variables.
Enables cross-tradition comparison via canonical shocks.

5 standard responses: output, employment, inflation, interest_rate, distribution
4 canonical shocks: fiscal, monetary, supply, distribution
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field


STANDARD_RESPONSES = {
    'output': 'Normalized output response (% deviation from baseline)',
    'employment': 'Employment response (% deviation)',
    'inflation': 'Inflation response (pp deviation)',
    'interest_rate': 'Interest rate response (pp deviation)',
    'distribution': 'Wage/profit share response (pp deviation)',
}

STANDARD_SHOCKS = {
    'fiscal': {'description': 'Government spending +1% of baseline GDP', 'param': 'G', 'size_pct': 1.0},
    'monetary': {'description': 'Interest rate +25bp', 'param': 'r', 'size_abs': 0.0025},
    'supply': {'description': 'Productivity +1%', 'param': 'productivity', 'size_pct': 1.0},
    'distribution': {'description': 'Profit share +1pp', 'param': 'h', 'size_abs': 0.01},
}


@dataclass
class TraditionAdapter:
    """Maps a tradition's native variables to standard responses."""
    tradition: str
    output_var: Optional[str] = None
    output_transform: str = 'level'  # 'level', 'gap', 'growth', 'utilization'
    employment_var: Optional[str] = None
    inflation_var: Optional[str] = None
    interest_rate_var: Optional[str] = None
    distribution_var: Optional[str] = None
    shock_map: Dict[str, Dict] = field(default_factory=dict)

    def _resolve_var(self, name: str, columns: list, model: Any = None) -> Optional[str]:
        """Resolve standard variable name to native column.
        Priority: model.OUTPUT_MAP > adapter declaration > fallback auto-detect."""
        # 1. Model's own OUTPUT_MAP (most authoritative)
        if model is not None and hasattr(model, 'OUTPUT_MAP'):
            mapped = model.OUTPUT_MAP.get(name)
            if mapped and mapped in columns:
                return mapped
            if mapped is None:
                return None  # Model explicitly says it can't produce this

        # 2. Adapter tradition-level declaration
        declared = getattr(self, f'{name}_var', None)
        if declared and declared in columns:
            return declared

        # 3. Fallback auto-detection
        FALLBACKS = {
            'output': ['Y', 'Yk', 'GDP', 'y', 'x'],
            'employment': ['N', 'NT', 'n_alive', 'L'],
            'inflation': ['PI', 'pi', 'inflation', 'P'],
            'interest_rate': ['r', 'r_b', 'Rb', 'i', 'Rl', 'r_bL'],
            'distribution': ['h', 'v', 'omega', 'labor_share'],
        }
        for fb in FALLBACKS.get(name, []):
            if fb in columns:
                return fb
        return None

    def compute_responses(self, baseline: pd.DataFrame, shocked: pd.DataFrame,
                           model: Any = None) -> pd.DataFrame:
        T = min(len(baseline), len(shocked))
        responses = pd.DataFrame(index=range(T))
        cols = list(baseline.columns)

        for std_name, native_var, transform in [
            ('output', self._resolve_var('output', cols, model), self.output_transform),
            ('employment', self._resolve_var('employment', cols, model), 'level'),
            ('inflation', self._resolve_var('inflation', cols, model), 'pp'),
            ('interest_rate', self._resolve_var('interest_rate', cols, model), 'pp'),
            ('distribution', self._resolve_var('distribution', cols, model), 'pp'),
        ]:
            if native_var is None or native_var not in baseline.columns:
                responses[std_name] = np.nan
                continue

            base_vals = baseline[native_var].values[:T]
            shock_vals = shocked[native_var].values[:T]

            if transform == 'level':
                base_mean = np.mean(base_vals[max(T//2, 1):])
                if abs(base_mean) > 1e-10:
                    responses[std_name] = (shock_vals - base_vals) / abs(base_mean) * 100
                else:
                    responses[std_name] = shock_vals - base_vals
            elif transform == 'gap':
                responses[std_name] = (shock_vals - base_vals) * 100
            elif transform == 'growth':
                responses[std_name] = (shock_vals - base_vals) * 100
            elif transform == 'utilization':
                responses[std_name] = (shock_vals - base_vals) * 100
            elif transform == 'pp':
                responses[std_name] = (shock_vals - base_vals) * 100

        return responses


# Pre-built adapters for each tradition
ADAPTERS = {
    'SFC': TraditionAdapter(
        tradition='SFC', output_var='Y', output_transform='level',
        employment_var='N', inflation_var=None, interest_rate_var=None,
        distribution_var=None,
        shock_map={'fiscal': {'param': 'G', 'type': 'constructor', 'pct': True}},
    ),
    'DSGE': TraditionAdapter(
        tradition='DSGE', output_var='y', output_transform='gap',
        employment_var=None, inflation_var='pi', interest_rate_var='r',
        distribution_var=None,
        shock_map={'monetary': {'param': 'shock_size', 'type': 'solve_kwarg'}},
    ),
    'NK': TraditionAdapter(
        tradition='NK', output_var='Y', output_transform='level',
        employment_var=None, inflation_var=None, interest_rate_var=None,
        distribution_var=None,
        shock_map={'fiscal': {'param': 'G', 'type': 'constructor', 'pct': True}},
    ),
    'RBC': TraditionAdapter(
        tradition='RBC', output_var='Y', output_transform='level',
        employment_var='L', inflation_var=None, interest_rate_var='r',
        distribution_var=None,
        shock_map={'supply': {'param': 'sigma_eps', 'type': 'constructor'}},
    ),
    'Kaleckian': TraditionAdapter(
        tradition='Kaleckian', output_var='u', output_transform='utilization',
        employment_var=None, inflation_var=None, interest_rate_var=None,
        distribution_var='h' if False else None,
        shock_map={'distribution': {'param': 'h', 'type': 'constructor', 'abs': True}},
    ),
    'Sraffian': TraditionAdapter(
        tradition='Sraffian', output_var='u', output_transform='utilization',
        employment_var=None, inflation_var=None, interest_rate_var=None,
        distribution_var='v',
        shock_map={},
    ),
    'VAR': TraditionAdapter(
        tradition='VAR', output_var=None, output_transform='level',
        shock_map={},
    ),
    'HetAgent': TraditionAdapter(
        tradition='HetAgent', output_var='Y', output_transform='level',
        employment_var=None, inflation_var=None, interest_rate_var='r',
        distribution_var=None,
        shock_map={},
    ),
    'OG': TraditionAdapter(
        tradition='OG', output_var='Y', output_transform='level',
        employment_var=None, inflation_var=None, interest_rate_var='r',
        distribution_var=None,
        shock_map={'fiscal': {'param': 'n', 'type': 'constructor'}},
    ),
    'IO': TraditionAdapter(
        tradition='IO', output_var='Y_m', output_transform='level',
        employment_var='L_m', inflation_var=None, interest_rate_var=None,
        distribution_var=None,
        shock_map={},
    ),
    'ABM': TraditionAdapter(
        tradition='ABM', output_var='GDP', output_transform='level',
        employment_var=None, inflation_var=None, interest_rate_var=None,
        distribution_var=None,
        shock_map={},
    ),
}


def get_adapter(tradition: str) -> TraditionAdapter:
    return ADAPTERS.get(tradition, TraditionAdapter(tradition=tradition))


class StandardExperiment:
    """Run a canonical shock across all compatible models."""

    def __init__(self, shock_type: str = 'fiscal', periods: int = 40):
        if shock_type not in STANDARD_SHOCKS:
            raise ValueError(f"Unknown shock: {shock_type}. Choose from {list(STANDARD_SHOCKS.keys())}")
        self.shock_type = shock_type
        self.shock_config = STANDARD_SHOCKS[shock_type]
        self.periods = periods
        self.results = {}
        self.multipliers = {}

    def _apply_fiscal_shock(self, model, adapter: TraditionAdapter) -> tuple:
        """Apply fiscal shock: solve baseline then shocked version."""
        model_class = type(model)
        init_params = model.parameters.copy()

        baseline = model.solve(periods=self.periods)

        if hasattr(model, 'G_value'):
            G_base = model.G_value
            G_shock = G_base * 1.01
            shocked_model = model_class(**{**self._extract_constructor_args(model), 'G': G_shock})
            shocked = shocked_model.solve(periods=self.periods)
            dG = G_shock - G_base
        elif 'G' in init_params:
            G_base = init_params['G']
            new_params = {**self._extract_constructor_args(model), 'G': G_base * 1.01}
            shocked_model = model_class(**new_params)
            shocked = shocked_model.solve(periods=self.periods)
            dG = G_base * 0.01
        else:
            return baseline, baseline, 0.0

        return baseline, shocked, dG

    def _extract_constructor_args(self, model) -> dict:
        """Extract constructor arguments from model parameters."""
        import inspect
        sig = inspect.signature(type(model).__init__)
        args = {}
        for name, param in sig.parameters.items():
            if name == 'self':
                continue
            if name in model.parameters:
                args[name] = model.parameters[name]
            elif hasattr(model, f'{name}_value'):
                args[name] = getattr(model, f'{name}_value')
            elif hasattr(model, name):
                val = getattr(model, name)
                if isinstance(val, (int, float, str, bool)):
                    args[name] = val
        return args

    def run_model(self, model, label: Optional[str] = None) -> pd.DataFrame:
        """Run experiment on a single model."""
        adapter = get_adapter(model.tradition)
        label = label or f"{model.name} [{model.tradition}]"

        try:
            if self.shock_type == 'fiscal':
                baseline, shocked, dG = self._apply_fiscal_shock(model, adapter)
            else:
                baseline = model.solve(periods=self.periods)
                shocked = baseline
                dG = 0.0

            responses = adapter.compute_responses(baseline, shocked, model=model)
            responses['model'] = label
            responses['tradition'] = model.tradition

            if dG > 0 and 'output' in responses.columns:
                base_Y = baseline[adapter.output_var].values if adapter.output_var and adapter.output_var in baseline.columns else None
                if base_Y is not None:
                    Y_base_mean = np.mean(base_Y[max(len(base_Y)//2, 1):])
                    if abs(Y_base_mean) > 1e-10:
                        shock_Y = shocked[adapter.output_var].values
                        self.multipliers[label] = {
                            'impact': (shock_Y[1] - base_Y[1]) / dG if len(base_Y) > 1 else np.nan,
                            'peak': np.max(np.abs(shock_Y - base_Y)) / dG,
                            'long_run': (shock_Y[-1] - base_Y[-1]) / dG,
                            'cumulative': np.sum(shock_Y - base_Y) / dG,
                        }

            self.results[label] = responses
            return responses

        except Exception as e:
            self.results[label] = pd.DataFrame({'error': [str(e)]})
            return self.results[label]

    def run_all(self, models: list) -> pd.DataFrame:
        """Run experiment across all models."""
        for model in models:
            self.run_model(model)
        return self.to_dataframe()

    def to_dataframe(self) -> pd.DataFrame:
        """Combine all results into a single DataFrame."""
        frames = []
        for label, df in self.results.items():
            if 'error' not in df.columns:
                df_copy = df.copy()
                df_copy['period'] = range(len(df_copy))
                frames.append(df_copy)
        if frames:
            return pd.concat(frames, ignore_index=True)
        return pd.DataFrame()

    def multiplier_table(self) -> pd.DataFrame:
        """Summary table of fiscal multipliers."""
        if not self.multipliers:
            return pd.DataFrame()
        return pd.DataFrame(self.multipliers).T

    def capability_matrix(self, models: list) -> pd.DataFrame:
        """Which models can produce which standard responses.
        Checks actual model output variables, not just tradition defaults."""
        rows = []
        for model in models:
            adapter = get_adapter(model.tradition)
            # Probe actual model output to detect variables
            try:
                r = model.solve(periods=10)
                cols = list(r.columns)
            except Exception:
                cols = []
            row = {
                'model': model.name,
                'tradition': model.tradition,
                'output': adapter._resolve_var('output', cols, model) is not None,
                'employment': adapter._resolve_var('employment', cols, model) is not None,
                'inflation': adapter._resolve_var('inflation', cols, model) is not None,
                'interest_rate': adapter._resolve_var('interest_rate', cols, model) is not None,
                'distribution': adapter._resolve_var('distribution', cols, model) is not None,
            }
            rows.append(row)
        return pd.DataFrame(rows)
