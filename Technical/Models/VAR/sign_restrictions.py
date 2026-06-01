"""
Sign Restrictions VAR (Uhlig 2005)
=====================================

Agnostic identification via random rotation of the Cholesky factor.
For each random orthogonal matrix Q, check if IRFs satisfy sign
restrictions. Collect all valid rotations, report median + bands.

Reference: Uhlig (2005) JME
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class SignRestrictionsVAR(MacroModel):

    tradition = "VAR"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Sign Restrictions VAR", tradition="VAR",
            source_reference="Uhlig (2005) JME",
            solution_method="random rotation + sign checks",
            equations=[
                ModelEquation("SR.1", r"B = PQ, \quad Q'Q = I", "Rotated impact matrix", ["B","P","Q"]),
                ModelEquation("SR.2", r"\Theta^{(j)}_h = \Phi_h B^{(j)}", "Candidate IRF for rotation j", ["IRF"]),
                ModelEquation("SR.3", r"\text{Accept if } \text{sign}(\Theta) \text{ matches restrictions}", "Sign filter", []),
            ],
            output_variables={'output': None},
            mechanisms=[],
        )

    def __init__(self, data: pd.DataFrame, var_names: Optional[List[str]] = None,
                 lags: int = 4, n_rotations: int = 1000,
                 restrictions: Optional[Dict] = None):
        super().__init__(name="Sign Restrictions VAR",
                         description="Agnostic identification (Uhlig 2005)")
        self.data = data
        self.var_names = var_names or list(data.columns)
        self.lags = lags
        self.n_rotations = n_rotations
        self.restrictions = restrictions or {}
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.var_names:
            self.add_variable(name, f'VAR variable: {name}', var_type='endogenous')

    def _random_orthogonal(self, n: int, rng) -> np.ndarray:
        H = rng.standard_normal((n, n))
        Q, R = np.linalg.qr(H)
        Q = Q @ np.diag(np.sign(np.diag(R)))
        return Q

    def _check_restrictions(self, irfs: np.ndarray, shock_col: int) -> bool:
        for var_name, (sign, horizon) in self.restrictions.items():
            if var_name not in self.var_names:
                continue
            var_idx = self.var_names.index(var_name)
            for h in range(min(horizon + 1, irfs.shape[0])):
                if sign == '+' and irfs[h, var_idx, shock_col] < 0:
                    return False
                if sign == '-' and irfs[h, var_idx, shock_col] > 0:
                    return False
        return True

    def solve(self, periods: int = 20, **kwargs) -> pd.DataFrame:
        from statsmodels.tsa.api import VAR as StatsVAR

        shock_col = kwargs.get('shock_col', 0)
        seed = kwargs.get('seed', 42)
        rng = np.random.default_rng(seed)

        model = StatsVAR(self.data[self.var_names])
        fitted = model.fit(self.lags)
        sigma = fitted.sigma_u
        P = np.linalg.cholesky(sigma)

        n = len(self.var_names)
        ma_coefs = fitted.ma_rep(periods)

        accepted = []
        for _ in range(self.n_rotations):
            Q = self._random_orthogonal(n, rng)
            B = P @ Q
            irfs = np.zeros((periods + 1, n, n))
            for h in range(periods + 1):
                irfs[h] = ma_coefs[h] @ B

            if self._check_restrictions(irfs, shock_col):
                accepted.append(irfs[:, :, shock_col])

        if len(accepted) == 0:
            raise ValueError("No rotations satisfied the sign restrictions")

        accepted = np.array(accepted)
        median_irf = np.median(accepted, axis=0)
        lo = np.percentile(accepted, 16, axis=0)
        hi = np.percentile(accepted, 84, axis=0)

        data_out = {}
        for j, name in enumerate(self.var_names):
            data_out[f'{name}_median'] = median_irf[:, j]
            data_out[f'{name}_lo16'] = lo[:, j]
            data_out[f'{name}_hi84'] = hi[:, j]
        data_out['n_accepted'] = [len(accepted)] + [np.nan] * periods

        self.results = pd.DataFrame(data_out)
        self.results.index.name = 'horizon'
        return self.results


    def solve_penalty(self, periods: int = 20, **kwargs) -> pd.DataFrame:
        """Uhlig (2005) penalty function approach.

        Minimizes a penalty for sign restriction violations instead of
        pure accept/reject. Finds the single best impulse vector.
        """
        from statsmodels.tsa.api import VAR as StatsVAR
        from scipy.optimize import minimize

        shock_col = kwargs.get('shock_col', 0)
        model = StatsVAR(self.data[self.var_names])
        fitted = model.fit(self.lags)
        sigma = fitted.sigma_u
        P = np.linalg.cholesky(sigma)
        n = len(self.var_names)
        ma_coefs = fitted.ma_rep(periods)

        def penalty(angles):
            # Construct impulse vector from angles (Givens rotations)
            q = np.zeros(n)
            q[0] = np.cos(angles[0]) if len(angles) > 0 else 1.0
            for i in range(1, min(len(angles) + 1, n)):
                q[i] = np.sin(angles[i-1]) if i < len(angles) else 0
                for j in range(i):
                    q[i] *= np.cos(angles[j]) if j < len(angles) else 1
            q = q / max(np.linalg.norm(q), 1e-10)

            a = P @ q
            irfs = np.zeros((periods + 1, n))
            for h in range(periods + 1):
                irfs[h] = ma_coefs[h] @ a

            pen = 0.0
            for var_name, (sign, horizon) in self.restrictions.items():
                if var_name not in self.var_names:
                    continue
                var_idx = self.var_names.index(var_name)
                for h in range(min(horizon + 1, periods + 1)):
                    val = irfs[h, var_idx]
                    if sign == '+' and val < 0:
                        pen += val ** 2
                    elif sign == '-' and val > 0:
                        pen += val ** 2
            return pen

        best_pen = float('inf')
        best_irfs = None
        rng = np.random.default_rng(kwargs.get('seed', 42))

        for _ in range(kwargs.get('n_starts', 200)):
            x0 = rng.uniform(-np.pi, np.pi, size=n - 1)
            res = minimize(penalty, x0, method='Nelder-Mead',
                          options={'maxiter': 200, 'xatol': 1e-6})
            if res.fun < best_pen:
                best_pen = res.fun
                angles = res.x
                q = np.zeros(n)
                q[0] = np.cos(angles[0]) if len(angles) > 0 else 1.0
                for i in range(1, min(len(angles) + 1, n)):
                    q[i] = np.sin(angles[i-1]) if i < len(angles) else 0
                    for j in range(i):
                        q[i] *= np.cos(angles[j]) if j < len(angles) else 1
                q = q / max(np.linalg.norm(q), 1e-10)
                a = P @ q
                irfs = np.zeros((periods + 1, n))
                for h in range(periods + 1):
                    irfs[h] = ma_coefs[h] @ a
                best_irfs = irfs

        data_out = {}
        for j, name in enumerate(self.var_names):
            data_out[f'{name}_penalty'] = best_irfs[:, j]
        data_out['penalty'] = [best_pen] + [np.nan] * periods

        return pd.DataFrame(data_out)


if __name__ == "__main__":
    print("=" * 70)
    print("Sign Restrictions VAR (Uhlig 2005)")
    print("=" * 70)
    np.random.seed(42)
    T = 200
    data = pd.DataFrame(np.random.randn(T, 3), columns=['output', 'prices', 'rate'])

    restrictions = {
        'output': ('-', 3),
        'rate': ('+', 0),
    }
    m = SignRestrictionsVAR(data, lags=2, n_rotations=500, restrictions=restrictions)
    r = m.solve(periods=15, shock_col=2)
    n_acc = int(r['n_accepted'].iloc[0])
    print(f"Accepted rotations: {n_acc}/500")
    print(f"Output median IRF (first 5): {[f'{x:.4f}' for x in r['output_median'].values[:5]]}")
    print("Sign Restrictions VAR test complete!")
