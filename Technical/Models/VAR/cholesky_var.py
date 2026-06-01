"""
Cholesky VAR — Recursive Identification
=========================================

Structural VAR with Cholesky (recursive) identification following Sims (1980).
Wraps statsmodels VAR with impulse response functions and forecast error
variance decomposition.

Ordering matters: variable listed first is assumed contemporaneously exogenous
to all others (standard monetary policy ordering: output, prices, interest rate).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class CholeskyVAR(MacroModel):

    tradition = "VAR"

    def __init__(self, data: pd.DataFrame, var_names: Optional[List[str]] = None, lags: int = 2):
        super().__init__(
            name="Cholesky VAR",
            description="Recursive identification SVAR (Sims 1980)"
        )
        self.data = data
        self.var_names = var_names or list(data.columns)
        self.lags = lags
        self._model = None
        self._fitted = None
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.var_names:
            self.add_variable(name, f'VAR variable: {name}', var_type='endogenous')

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Cholesky VAR", tradition="VAR",
            source_reference="Sims (1980) Econometrica",
            solution_method="OLS + Cholesky decomposition",
            equations=[
                ModelEquation("VAR.1", r"y_t = A_1 y_{t-1} + ... + A_p y_{t-p} + u_t", "Reduced-form VAR", ["y"]),
                ModelEquation("VAR.2", r"\Sigma_u = PP'", "Cholesky factorization", ["P"]),
                ModelEquation("VAR.3", r"\Theta_h = \Phi_h P", "Structural IRF at horizon h", ["IRF"]),
            ],
            output_variables={'output': None, 'inflation': None},
            mechanisms=[],
        )

    def get_steady_state(self) -> Dict[str, float]:
        return {col: self.data[col].mean() for col in self.var_names}

    def solve(self, periods: int = 20, **kwargs) -> pd.DataFrame:
        from statsmodels.tsa.api import VAR as StatsVAR

        self._model = StatsVAR(self.data[self.var_names])
        self._fitted = self._model.fit(self.lags)

        irf = self._fitted.irf(periods)
        self.results = pd.DataFrame()
        for i, shock_var in enumerate(self.var_names):
            for j, resp_var in enumerate(self.var_names):
                col_name = f'{resp_var}_to_{shock_var}'
                self.results[col_name] = irf.irfs[:, j, i]

        self.results.index.name = 'horizon'
        return self.results

    def impulse_responses(self, periods: int = 20) -> np.ndarray:
        if self._fitted is None:
            self.solve(periods)
        return self._fitted.irf(periods).irfs

    def variance_decomposition(self, periods: int = 20) -> pd.DataFrame:
        if self._fitted is None:
            self.solve(periods)
        fevd = self._fitted.fevd(periods)
        rows = []
        for h in range(periods):
            for j, resp_var in enumerate(self.var_names):
                row = {'horizon': h + 1, 'variable': resp_var}
                for i, shock_var in enumerate(self.var_names):
                    row[f'share_{shock_var}'] = fevd.decomp[j][h, i]
                rows.append(row)
        return pd.DataFrame(rows)

    def bootstrap_irfs(self, periods: int = 20, n_boot: int = 1000,
                        ci: float = 0.90) -> dict:
        """Bootstrapped confidence bands for IRFs."""
        if self._fitted is None:
            self.solve(periods)

        irf_obj = self._fitted.irf(periods)
        n_vars = len(self.var_names)
        boot_irfs = np.zeros((n_boot, periods + 1, n_vars, n_vars))

        residuals = self._fitted.resid
        T = len(residuals)

        for b in range(n_boot):
            idx = np.random.randint(0, T, size=T)
            boot_resid = residuals.iloc[idx].values
            boot_data = np.zeros_like(self.data[self.var_names].values)
            coefs = self._fitted.coefs
            intercept = self._fitted.coefs_exog[:, 0] if self._fitted.coefs_exog.shape[1] > 0 else np.zeros(n_vars)
            for t in range(self.lags, len(boot_data)):
                boot_data[t] = intercept.copy()
                for lag in range(self.lags):
                    boot_data[t] += coefs[lag] @ boot_data[t - lag - 1]
                boot_data[t] += boot_resid[t - self.lags]

            from statsmodels.tsa.api import VAR as StatsVAR
            try:
                boot_model = StatsVAR(pd.DataFrame(boot_data, columns=self.var_names))
                boot_fit = boot_model.fit(self.lags)
                boot_irf = boot_fit.irf(periods)
                boot_irfs[b] = boot_irf.irfs
            except Exception:
                boot_irfs[b] = irf_obj.irfs

        alpha = (1 - ci) / 2
        lower = np.percentile(boot_irfs, alpha * 100, axis=0)
        upper = np.percentile(boot_irfs, (1 - alpha) * 100, axis=0)
        median = np.percentile(boot_irfs, 50, axis=0)

        return {'median': median, 'lower': lower, 'upper': upper, 'point': irf_obj.irfs}

    def granger_causality(self, caused: str, causing: str, signif: float = 0.05) -> Dict:
        """Granger causality test: does 'causing' Granger-cause 'caused'?"""
        if self._fitted is None:
            self.solve()
        result = self._fitted.test_causality(caused, causing, kind='f')
        return {
            'test_stat': result.test_statistic,
            'p_value': result.pvalue,
            'reject': result.pvalue < signif,
            'caused': caused,
            'causing': causing,
        }

    def summary(self) -> str:
        base = super().summary()
        if self._fitted is not None:
            base += f"\nLags: {self.lags}"
            base += f"\nAIC: {self._fitted.aic:.4f}"
            base += f"\nBIC: {self._fitted.bic:.4f}"
            base += f"\nObs: {self._fitted.nobs}"
        return base


if __name__ == "__main__":
    print("=" * 70)
    print("Cholesky VAR — Recursive Identification (Sims 1980)")
    print("=" * 70)

    np.random.seed(42)
    T = 200
    eps = np.random.randn(T, 3) * 0.5
    y = np.zeros((T, 3))
    for t in range(2, T):
        y[t, 0] = 0.8 * y[t-1, 0] + 0.1 * y[t-1, 2] + eps[t, 0]
        y[t, 1] = 0.3 * y[t-1, 0] + 0.6 * y[t-1, 1] + eps[t, 1]
        y[t, 2] = -0.2 * y[t-1, 1] + 0.5 * y[t-1, 2] + eps[t, 2]

    data = pd.DataFrame(y, columns=['output', 'prices', 'interest_rate'])

    model = CholeskyVAR(data, lags=2)
    irfs = model.solve(periods=20)

    print(f"\n{model.summary()}")
    print(f"\nIRF columns: {list(irfs.columns)}")
    print(f"\nResponse of output to output shock (first 5 periods):")
    print(irfs['output_to_output'].head().to_string())
    print(f"\nResponse of output to interest_rate shock (first 5 periods):")
    print(irfs['output_to_interest_rate'].head().to_string())

    fevd = model.variance_decomposition(periods=10)
    print(f"\nVariance decomposition of output at horizon 10:")
    output_h10 = fevd[(fevd['variable'] == 'output') & (fevd['horizon'] == 5)]
    print(output_h10.to_string(index=False))

    print("\nCholesky VAR test complete!")
