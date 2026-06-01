"""
Solow (1956) Exogenous Growth Model
=====================================

The foundational neoclassical growth model.
Capital per effective worker: dk/dt = s*f(k) - (n+g+delta)*k
Golden rule: f'(k*) = n+g+delta

Reference: Solow (1956), Romer (2019) Ch. 1
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class SolowGrowth(MacroModel):

    tradition = "RBC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': None, 'investment': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Solow Growth", tradition="RBC",
            source_reference="Solow (1956)",
            equations=[
                ModelEquation("S.1", r"\dot{k} = sf(k) - (n+g+\delta)k", "Capital per effective worker", ["k"]),
                ModelEquation("S.2", r"k^* = [s/(n+g+\delta)]^{1/(1-\alpha)}", "Steady-state capital", ["k"]),
                ModelEquation("S.3", r"s_{GR} = \alpha", "Golden rule savings rate", source="Solow (1956)"),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    def __init__(
        self,
        s: float = 0.2,
        alpha: float = 0.33,
        delta: float = 0.05,
        n: float = 0.01,
        g: float = 0.02,
        A0: float = 1.0,
    ):
        super().__init__(
            name="Solow Growth",
            description="Exogenous growth model (Solow 1956)"
        )
        self.set_parameter('s', s)
        self.set_parameter('alpha', alpha)
        self.set_parameter('delta', delta)
        self.set_parameter('n', n)
        self.set_parameter('g', g)
        self.set_parameter('A0', A0)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('k', 'Capital per effective worker'), ('y', 'Output per effective worker'),
            ('c', 'Consumption per effective worker'), ('i', 'Investment per effective worker'),
            ('Y', 'Total output'), ('K', 'Total capital'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        alpha, s, n, g, delta = p['alpha'], p['s'], p['n'], p['g'], p['delta']
        k_star = (s / (n + g + delta)) ** (1 / (1 - alpha))
        y_star = k_star ** alpha
        c_star = (1 - s) * y_star
        i_star = s * y_star
        return {'k': k_star, 'y': y_star, 'c': c_star, 'i': i_star}

    def golden_rule_savings(self) -> float:
        return self.parameters['alpha']

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha, s, n, g, delta = p['alpha'], p['s'], p['n'], p['g'], p['delta']
        k0 = kwargs.get('k0', self.get_steady_state()['k'] * 0.1)

        k = np.zeros(periods)
        y = np.zeros(periods)
        c = np.zeros(periods)
        inv = np.zeros(periods)
        Y_total = np.zeros(periods)
        K_total = np.zeros(periods)

        k[0] = k0
        L0 = 1.0
        for t in range(periods):
            y[t] = k[t] ** alpha
            inv[t] = s * y[t]
            c[t] = y[t] - inv[t]
            A_t = p['A0'] * (1 + g) ** t
            L_t = L0 * (1 + n) ** t
            Y_total[t] = y[t] * A_t * L_t
            K_total[t] = k[t] * A_t * L_t
            if t < periods - 1:
                k[t + 1] = k[t] + s * y[t] - (n + g + delta) * k[t]
                k[t + 1] = max(k[t + 1], 1e-10)

        self.results = pd.DataFrame({
            'k': k, 'y': y, 'c': c, 'i': inv, 'Y': Y_total, 'K': K_total,
        })
        self.results.index.name = 'period'
        return self.results
