"""
Shaikh Regulating Capitals Model
===================================

Turbulent profit rate equalisation across industries.
Capital flows toward high-profit sectors, driving rates toward
the regulating rate (set by most efficient reproducible technique).

r_i(t+1) = r_i(t) + alpha*(r_reg - r_i(t)) + noise
K_i(t+1) = K_i(t) * (1 + g_i(t))
g_i(t) = g_0 + g_1 * (r_i(t) - r_avg)

Reference: Shaikh (2016) Capitalism, Ch 7-9
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class ShaikhRegulating(MacroModel):

    tradition = "Sraffian"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Shaikh Regulating Capital", tradition="Sraffian",
            source_reference="Shaikh (2016) Capitalism, Ch. 7",
            equations=[
                ModelEquation("SH.1", r"r_i = \pi_i / K_i", "Sector profit rate", ["r"]),
                ModelEquation("SH.2", r"\Delta K_i / K_i = f(r_i - \bar{r})", "Capital flows toward high-profit sectors", ["K"]),
                ModelEquation("SH.3", r"\bar{r} = \sum_i (K_i/K) r_i", "Regulating (average) profit rate", ["r_avg"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': 'r_avg',
    }

    def __init__(self, n_sectors: int = 10, alpha: float = 0.1,
                 g_0: float = 0.03, g_1: float = 0.5, sigma_noise: float = 0.01,
                 r_reg: float = 0.10):
        super().__init__(name="Shaikh Regulating Capitals",
                         description="Turbulent profit rate equalisation (Shaikh 2016)")
        self.n_sectors = n_sectors
        self.set_parameter('alpha', alpha)
        self.set_parameter('g_0', g_0)
        self.set_parameter('g_1', g_1)
        self.set_parameter('sigma_noise', sigma_noise)
        self.set_parameter('r_reg', r_reg)
        self.setup_model()

    def setup_model(self) -> None:
        for i in range(self.n_sectors):
            self.add_variable(f'r_{i}', f'Profit rate sector {i}', var_type='endogenous')
            self.add_variable(f'K_{i}', f'Capital sector {i}', var_type='endogenous')

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        n = self.n_sectors
        seed = kwargs.get('seed', 42)
        rng = np.random.default_rng(seed)

        r = np.zeros((periods, n))
        K = np.zeros((periods, n))
        g = np.zeros((periods, n))

        r[0] = rng.uniform(0.02, 0.20, n)
        K[0] = rng.uniform(50, 150, n)

        for t in range(1, periods):
            r_avg = np.average(r[t-1], weights=K[t-1])
            for i in range(n):
                noise = rng.normal(0, p['sigma_noise'])
                r[t, i] = r[t-1, i] + p['alpha'] * (p['r_reg'] - r[t-1, i]) + noise
                r[t, i] = max(r[t, i], 0.001)
                g[t-1, i] = p['g_0'] + p['g_1'] * (r[t-1, i] - r_avg)
                K[t, i] = K[t-1, i] * (1 + g[t-1, i])

        data = {'r_avg': np.average(r, weights=K, axis=1),
                'r_std': np.std(r, axis=1),
                'K_total': np.sum(K, axis=1)}
        for i in range(n):
            data[f'r_{i}'] = r[:, i]
        self.results = pd.DataFrame(data)
        self.results.index.name = 'period'
        return self.results

    def convergence_speed(self) -> float:
        if self.results is None:
            self.solve()
        initial_std = self.results['r_std'].iloc[0]
        final_std = self.results['r_std'].iloc[-1]
        return final_std / initial_std


if __name__ == "__main__":
    print("=" * 70)
    print("Shaikh Regulating Capitals")
    print("=" * 70)
    m = ShaikhRegulating()
    r = m.solve(periods=200)
    print(f"Initial profit rate spread: std={r['r_std'].iloc[0]:.4f}")
    print(f"Final profit rate spread:   std={r['r_std'].iloc[-1]:.4f}")
    print(f"Convergence ratio: {m.convergence_speed():.3f}")
    print(f"Regulating rate: {m.parameters['r_reg']:.2f}, Final avg: {r['r_avg'].iloc[-1]:.4f}")
    print("Shaikh test complete!")
