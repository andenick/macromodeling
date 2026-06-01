"""
Blanchard-Quah SVAR — Long-Run Restrictions
=============================================

Structural VAR identified by the restriction that demand shocks have
zero long-run effect on output (Blanchard & Quah 1989).

Uses the Wold decomposition: DeltaX(t) = C(L)epsilon(t), then
rotates to structural shocks such that C(1) is lower-triangular
(Cholesky factorization of the long-run variance).

Variables: [output growth, unemployment] or any 2-variable system.

Reference: Blanchard & Quah (1989) AER, KB equations
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class BlanchardQuahVAR(MacroModel):

    tradition = "VAR"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Blanchard-Quah VAR", tradition="VAR",
            source_reference="Blanchard & Quah (1989) AER",
            solution_method="long-run restrictions via Wold decomposition",
            equations=[
                ModelEquation("BQ.1", r"\Theta(1) = \Phi(1)^{-1} S", "Long-run multiplier matrix", ["Theta","S"]),
                ModelEquation("BQ.2", r"S_{12}(1) = 0", "Demand shock has zero long-run effect on output", ["S"]),
                ModelEquation("BQ.3", r"SS' = \Sigma_u", "Variance decomposition", ["S"]),
            ],
            output_variables={'output': None},
            mechanisms=[],
        )

    def __init__(self, data: Optional[pd.DataFrame] = None,
                 var_names: Optional[List[str]] = None,
                 lags: int = 8):
        super().__init__(name="Blanchard-Quah SVAR",
                         description="Long-run restrictions identification (BQ 1989)")
        self.data = data
        self.var_names = var_names or ['dy', 'u']
        self.lags = lags
        self.set_parameter('lags', lags)
        self.setup_model()
        self._estimated = False

    def setup_model(self) -> None:
        for n in ['dy', 'u', 'supply_shock', 'demand_shock']:
            self.add_variable(n, n, var_type='endogenous')

    def _generate_sample_data(self, T: int = 200, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic data from a known structural model for testing."""
        rng = np.random.default_rng(seed)
        eps_s = rng.normal(0, 0.01, T)
        eps_d = rng.normal(0, 0.015, T)

        dy = np.zeros(T)
        u = np.zeros(T)

        for t in range(1, T):
            dy[t] = 0.3 * dy[t-1] - 0.1 * u[t-1] + eps_s[t] + 0.5 * eps_d[t]
            u[t] = -0.2 * dy[t-1] + 0.7 * u[t-1] - 0.3 * eps_s[t] + eps_d[t]

        return pd.DataFrame({'dy': dy, 'u': u})

    def estimate(self, data: Optional[pd.DataFrame] = None) -> Dict:
        """Estimate reduced-form VAR and recover structural shocks via BQ identification."""
        if data is not None:
            self.data = data
        if self.data is None:
            self.data = self._generate_sample_data()

        Y = self.data[self.var_names].values
        T, n = Y.shape
        p = self.lags

        # Construct VAR matrices
        X = np.ones((T - p, 1 + n * p))
        for i in range(p):
            X[:, 1 + i*n:1 + (i+1)*n] = Y[p-1-i:T-1-i, :]
        y = Y[p:, :]

        # OLS estimation
        B = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ B
        Sigma_u = resid.T @ resid / (T - p - n * p - 1)

        # Compute long-run multiplier C(1) = (I - A1 - A2 - ... - Ap)^{-1}
        A_sum = np.zeros((n, n))
        for i in range(p):
            A_sum += B[1 + i*n:1 + (i+1)*n, :].T

        C1 = np.linalg.inv(np.eye(n) - A_sum)

        # BQ identification: Cholesky factorization of C(1) @ Sigma_u @ C(1)'.T
        long_run_var = C1 @ Sigma_u @ C1.T
        P = np.linalg.cholesky(long_run_var)

        # Structural impact matrix: S = C(1)^{-1} @ P
        S = np.linalg.solve(C1, P)

        # Structural shocks
        structural_resid = np.linalg.solve(S, resid.T).T

        self._B = B
        self._Sigma_u = Sigma_u
        self._C1 = C1
        self._S = S
        self._resid = resid
        self._structural_resid = structural_resid
        self._estimated = True

        return {
            'B': B, 'Sigma_u': Sigma_u, 'C1': C1, 'S': S,
            'n_obs': T - p, 'lags': p
        }

    def impulse_response(self, periods: int = 40, shock_idx: int = 0,
                          shock_size: float = 1.0) -> pd.DataFrame:
        """Compute structural impulse response functions."""
        if not self._estimated:
            self.estimate()

        n = len(self.var_names)
        p = self.lags
        B = self._B
        S = self._S

        irf = np.zeros((periods, n))
        state = np.zeros(n * p)

        # Initial shock
        impulse = np.zeros(n)
        impulse[shock_idx] = shock_size
        structural_impulse = S @ impulse

        for t in range(periods):
            if t == 0:
                response = structural_impulse
            else:
                response = np.zeros(n)
                for i in range(p):
                    A_i = B[1 + i*n:1 + (i+1)*n, :].T
                    response += A_i @ state[i*n:(i+1)*n]

            irf[t] = response
            state = np.roll(state, n)
            state[:n] = response

        cols = [f'IRF_{v}_to_{"supply" if shock_idx == 0 else "demand"}' for v in self.var_names]
        return pd.DataFrame(irf, columns=cols)

    def solve(self, periods: int = 40, **kwargs) -> pd.DataFrame:
        """Estimate and return IRFs for both shocks."""
        self.estimate()

        irf_supply = self.impulse_response(periods=periods, shock_idx=0)
        irf_demand = self.impulse_response(periods=periods, shock_idx=1)

        result = pd.concat([irf_supply, irf_demand], axis=1)
        result['supply_shock'] = irf_supply.iloc[:, 0]
        result['demand_shock'] = irf_demand.iloc[:, 0]

        for v in self.var_names:
            if v not in result.columns:
                result[v] = 0.0

        self.results = result
        self.results.index.name = 'period'
        return self.results

    def check_long_run_restriction(self) -> float:
        """Verify that demand shocks have zero cumulative effect on output."""
        if not self._estimated:
            self.estimate()

        irf = self.impulse_response(periods=200, shock_idx=1)
        cumulative = irf.iloc[:, 0].cumsum().iloc[-1]
        return cumulative

    def variance_decomposition(self, periods: int = 40) -> pd.DataFrame:
        """Forecast error variance decomposition."""
        if not self._estimated:
            self.estimate()

        n = len(self.var_names)
        irf_s = self.impulse_response(periods=periods, shock_idx=0).values
        irf_d = self.impulse_response(periods=periods, shock_idx=1).values

        vd = {}
        for j, v in enumerate(self.var_names):
            cum_s = np.cumsum(irf_s[:, j] ** 2)
            cum_d = np.cumsum(irf_d[:, j] ** 2)
            total = cum_s + cum_d
            total = np.where(total > 0, total, 1.0)
            vd[f'{v}_supply_share'] = cum_s / total
            vd[f'{v}_demand_share'] = cum_d / total

        return pd.DataFrame(vd)


if __name__ == "__main__":
    print("=" * 70)
    print("Blanchard-Quah SVAR — Long-Run Restrictions")
    print("=" * 70)

    model = BlanchardQuahVAR()
    results = model.solve(periods=40)

    print(f"\nStructural impact matrix S:")
    print(model._S)
    print(f"\nLong-run multiplier C(1):")
    print(model._C1)

    lr_check = model.check_long_run_restriction()
    print(f"\nLong-run restriction check (demand→output cumulative): {lr_check:.6f}")

    vd = model.variance_decomposition(periods=20)
    print(f"\nVariance decomposition at h=20:")
    print(vd.iloc[-1].to_string())

    print("\nBlanchard-Quah test complete!")
