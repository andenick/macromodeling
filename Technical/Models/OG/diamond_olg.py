"""
Diamond (1965) Two-Period Overlapping Generations Model
========================================================

Young agents work, consume, and save. Old agents consume savings plus return.
Capital market equilibrium: K_{t+1} = s(w_t, r_{t+1}) * L_t / (1+n)

Steady state: k* solves k = s(f(k) - k*f'(k), f'(k)) / (1+n)
with Cobb-Douglas production and CRRA utility.

Reference: Diamond (1965), Romer (2019) Ch. 2
"""

import numpy as np
import pandas as pd
from typing import Dict
from scipy.optimize import brentq
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class DiamondOLG(MacroModel):

    tradition = "OG"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'C', 'wages': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Diamond OLG", tradition="OG",
            source_reference="Diamond (1965), Romer (2019) Ch. 2",
            has_expectations=True,
            equations=[
                ModelEquation("D.1", r"K_{t+1} = s(w_t, r_{t+1})L_t/(1+n)", "Capital market equilibrium", ["K","w","r"]),
                ModelEquation("D.2", r"w_t = (1-\alpha)f(k_t)", "Wage = marginal product of labor", ["w","k"]),
                ModelEquation("D.3", r"r_t = f'(k_t)", "Interest rate = marginal product of capital", ["r","k"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['forward_expectations', 'supply_determined'],
        )

    def __init__(
        self,
        alpha: float = 0.33,
        beta: float = 0.99 ** 30,
        sigma: float = 2.0,
        delta: float = 1.0,
        n: float = 0.01,
        A: float = 1.0,
    ):
        super().__init__(
            name="Diamond OLG",
            description="Two-period OLG with Cobb-Douglas production (Diamond 1965)"
        )
        self.set_parameter('alpha', alpha)
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('delta', delta)
        self.set_parameter('n', n)
        self.set_parameter('A', A)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('k', 'Capital per effective worker'),
            ('Y', 'Output'), ('K', 'Capital'), ('C', 'Total consumption'),
            ('w', 'Wage'), ('r', 'Interest rate'), ('s', 'Savings per worker'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _f(self, k: float) -> float:
        return self.parameters['A'] * k ** self.parameters['alpha']

    def _f_prime(self, k: float) -> float:
        p = self.parameters
        return p['A'] * p['alpha'] * k ** (p['alpha'] - 1)

    def _wage(self, k: float) -> float:
        p = self.parameters
        return (1 - p['alpha']) * self._f(k)

    def _savings(self, w: float, r_next: float) -> float:
        p = self.parameters
        beta, sigma = p['beta'], p['sigma']
        if sigma == 1.0:
            return w * beta / (1 + beta)
        R = 1 + r_next - p['delta']
        if R <= 0:
            return w * beta / (1 + beta)
        denom = 1 + beta ** (-1 / sigma) * R ** ((sigma - 1) / sigma)
        return w / denom

    def _k_next(self, k: float) -> float:
        p = self.parameters
        w = self._wage(k)
        r_next_guess = self._f_prime(k) - p['delta']
        s = self._savings(w, r_next_guess)
        return s / (1 + p['n'])

    def get_steady_state(self) -> Dict[str, float]:
        def residual(k):
            return self._k_next(k) - k

        k_star = brentq(residual, 0.001, 100.0)
        p = self.parameters
        y = self._f(k_star)
        w = self._wage(k_star)
        r = self._f_prime(k_star)
        s = self._savings(w, r - p['delta'])
        return {
            'k': k_star, 'Y': y, 'K': k_star, 'w': w,
            'r': r, 's': s, 'C': y - s,
        }

    def check_dynamic_efficiency(self) -> Dict[str, object]:
        ss = self.get_steady_state()
        p = self.parameters
        r_net = ss['r'] - p['delta']
        efficient = r_net > p['n']
        return {
            'r_net': r_net, 'n': p['n'], 'efficient': efficient,
            'diagnosis': 'dynamically efficient' if efficient else 'dynamically inefficient',
        }

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        k0 = kwargs.get('k0', self.get_steady_state()['k'] * 0.5)

        k = np.zeros(periods)
        Y = np.zeros(periods)
        w = np.zeros(periods)
        r = np.zeros(periods)
        s = np.zeros(periods)
        C = np.zeros(periods)

        k[0] = k0
        for t in range(periods):
            Y[t] = self._f(k[t])
            w[t] = self._wage(k[t])
            r[t] = self._f_prime(k[t])
            s[t] = self._savings(w[t], r[t] - p['delta'])
            C[t] = Y[t] - s[t]
            if t < periods - 1:
                k[t + 1] = self._k_next(k[t])

        self.results = pd.DataFrame({
            'k': k, 'Y': Y, 'K': k, 'w': w, 'r': r, 's': s, 'C': C,
        })
        self.results.index.name = 'period'
        return self.results
