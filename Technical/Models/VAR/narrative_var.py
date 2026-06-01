"""
Narrative / Proxy SVAR (Romer-Romer 2004)
============================================

External instrument (proxy) identification for structural VARs.
Uses an external instrument z_t that is correlated with the structural
shock of interest but uncorrelated with other shocks.

Two-stage approach:
1. Estimate reduced-form VAR, extract residuals
2. Regress residuals on instrument z_t (2SLS)

Reference: Romer & Romer (2004), Stock & Watson (2018)
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class NarrativeVAR(MacroModel):

    tradition = "VAR"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Narrative/Proxy VAR", tradition="VAR",
            source_reference="Romer & Romer (2004), Stock & Watson (2012)",
            solution_method="2SLS / external instruments",
            equations=[
                ModelEquation("NV.1", r"u_t = B\varepsilon_t", "Structural shocks", ["u"]),
                ModelEquation("NV.2", r"E[z_t \varepsilon'_{j,t}] \neq 0", "Relevance: instrument correlated with shock j", ["z"]),
                ModelEquation("NV.3", r"E[z_t \varepsilon'_{k,t}] = 0, k \neq j", "Exogeneity: instrument uncorrelated with other shocks", ["z"]),
            ],
            output_variables={'output': None},
            mechanisms=[],
        )

    def __init__(self, data: pd.DataFrame, instrument: pd.Series,
                 var_names: Optional[List[str]] = None, lags: int = 4,
                 instrument_var: int = 0):
        super().__init__(name="Narrative/Proxy SVAR",
                         description="External instrument SVAR (Romer-Romer 2004)")
        self.data = data
        self.instrument = instrument
        self.var_names = var_names or list(data.columns)
        self.lags = lags
        self.instrument_var = instrument_var
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.var_names:
            self.add_variable(name, f'VAR variable: {name}', var_type='endogenous')

    def solve(self, periods: int = 20, **kwargs) -> pd.DataFrame:
        from statsmodels.tsa.api import VAR as StatsVAR

        model = StatsVAR(self.data[self.var_names])
        fitted = model.fit(self.lags)
        resids = fitted.resid

        z = self.instrument.values[-len(resids):]
        u_target = resids.iloc[:, self.instrument_var].values

        # First stage: regress target residual on instrument
        valid = ~np.isnan(z) & ~np.isnan(u_target)
        z_clean = z[valid]
        u_clean = u_target[valid]

        if len(z_clean) < 10:
            raise ValueError("Too few valid instrument observations")

        # Simple IV: b = Cov(z, u_target) / Var(z)
        b_first = np.cov(z_clean, u_clean)[0, 1] / np.var(z_clean)
        u_hat = b_first * z_clean

        # Second stage: scale other residuals by the instrumented shock
        n = len(self.var_names)
        impact = np.zeros(n)
        resid_vals = resids.values[valid]
        for j in range(n):
            impact[j] = np.cov(u_hat, resid_vals[:, j])[0, 1] / np.var(u_hat)

        # Normalise so target variable has unit impact
        impact = impact / abs(impact[self.instrument_var])

        # Propagate through MA representation
        ma_coefs = fitted.ma_rep(periods)
        irfs = np.zeros((periods + 1, n))
        for h in range(periods + 1):
            irfs[h] = ma_coefs[h] @ impact

        data_out = {name: irfs[:, j] for j, name in enumerate(self.var_names)}
        self.results = pd.DataFrame(data_out)
        self.results.index.name = 'horizon'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Narrative/Proxy SVAR (Romer-Romer style)")
    print("=" * 70)
    np.random.seed(42)
    T = 300
    true_shock = np.random.randn(T) * 0.5
    instrument = true_shock + np.random.randn(T) * 0.3
    y = np.zeros((T, 3))
    for t in range(1, T):
        y[t, 0] = 0.8*y[t-1,0] - 0.3*true_shock[t]
        y[t, 1] = 0.5*y[t-1,1] + 0.2*y[t-1,0]
        y[t, 2] = 0.3*y[t-1,2] + true_shock[t] + np.random.randn()*0.1

    data = pd.DataFrame(y, columns=['output', 'prices', 'rate'])
    m = NarrativeVAR(data, pd.Series(instrument), lags=2, instrument_var=2)
    r = m.solve(periods=15)
    print(f"Impact of rate shock on output: {r['output'].iloc[0]:.4f}")
    print(f"Output IRF (first 5): {[f'{x:.4f}' for x in r['output'].values[:5]]}")
    print("Narrative VAR test complete!")
