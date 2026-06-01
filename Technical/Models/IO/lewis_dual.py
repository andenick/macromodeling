"""
Lewis (1954) Dual Economy Model
=================================

Unlimited supply of labour from the traditional sector drives
modern sector capital accumulation until the turning point.

Modern sector: Y_m = A * K^alpha * L_m^(1-alpha)
Traditional sector: subsistence wage w_bar
While MPL_m > w_bar: modern sector absorbs traditional labour.
Turning point: surplus labour exhausted, wages start rising.

Reference: Lewis (1954), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class LewisDualEconomy(MacroModel):

    tradition = "IO"
    OUTPUT_MAP = {
        'output': 'Y_m', 'employment': 'L_m', 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'wages': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Lewis Dual Economy", tradition="IO",
            source_reference="Lewis (1954)",
            equations=[
                ModelEquation("L.1", r"Y_m = AK^\alpha L_m^{1-\alpha}", "Modern sector production", ["Y_m","K","L_m"]),
                ModelEquation("L.2", r"MPL = A(1-\alpha)(K/L_m)^\alpha", "Marginal product of labor", ["MPL","K","L_m"]),
                ModelEquation("L.3", r"w = \max(MPL, \bar{w})", "Wage = max(MPL, subsistence)", ["w","MPL"]),
                ModelEquation("L.4", r"K_{t+1} = K_t + s \cdot \pi_t", "Capital from reinvested profits", ["K"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    def __init__(
        self,
        A: float = 1.0,
        alpha: float = 0.3,
        w_bar: float = 1.0,
        L_total: float = 100.0,
        s: float = 0.3,
        K0: float = 10.0,
    ):
        super().__init__(
            name="Lewis Dual Economy",
            description="Surplus labour and structural transformation (Lewis 1954)"
        )
        self.set_parameter('A', A)
        self.set_parameter('alpha', alpha)
        self.set_parameter('w_bar', w_bar)
        self.set_parameter('L_total', L_total)
        self.set_parameter('s', s)
        self.set_parameter('K0', K0)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y_m', 'Modern sector output'), ('K', 'Capital stock'),
            ('L_m', 'Modern sector labour'), ('L_t', 'Traditional sector labour'),
            ('w', 'Wage'), ('profit', 'Profit'), ('MPL', 'Marginal product of labour'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _mpk(self, K: float, L: float) -> float:
        p = self.parameters
        return p['A'] * p['alpha'] * (K / L) ** (p['alpha'] - 1) if L > 0 else 0

    def _mpl(self, K: float, L: float) -> float:
        p = self.parameters
        return p['A'] * (1 - p['alpha']) * (K / L) ** p['alpha'] if L > 0 else float('inf')

    def _output(self, K: float, L: float) -> float:
        p = self.parameters
        return p['A'] * K ** p['alpha'] * L ** (1 - p['alpha'])

    def find_turning_point(self) -> Optional[int]:
        if self.results is None:
            self.solve()
        w = self.results['w'].values
        w_bar = self.parameters['w_bar']
        for t in range(1, len(w)):
            if w[t] > w_bar * 1.01:
                return t
        return None

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        K = np.zeros(periods)
        L_m = np.zeros(periods)
        L_t = np.zeros(periods)
        Y_m = np.zeros(periods)
        w = np.zeros(periods)
        profit = np.zeros(periods)
        MPL = np.zeros(periods)

        K[0] = p['K0']

        for t in range(periods):
            # Find modern sector labour: hire until MPL = w_bar (or run out of traditional labour)
            # MPL = A*(1-alpha)*(K/L)^alpha = w_bar => L = K * (A*(1-alpha)/w_bar)^(1/alpha)
            L_demand = K[t] * (p['A'] * (1 - p['alpha']) / p['w_bar']) ** (1 / p['alpha'])
            L_m[t] = min(L_demand, p['L_total'])
            L_t[t] = p['L_total'] - L_m[t]

            Y_m[t] = self._output(K[t], L_m[t])
            MPL[t] = self._mpl(K[t], L_m[t])

            if L_m[t] >= p['L_total']:
                w[t] = MPL[t]
            else:
                w[t] = p['w_bar']

            profit[t] = Y_m[t] - w[t] * L_m[t]

            if t < periods - 1:
                investment = p['s'] * profit[t]
                K[t + 1] = K[t] + max(investment, 0)

        self.results = pd.DataFrame({
            'Y_m': Y_m, 'K': K, 'L_m': L_m, 'L_t': L_t,
            'w': w, 'profit': profit, 'MPL': MPL,
        })
        self.results.index.name = 'period'
        return self.results
