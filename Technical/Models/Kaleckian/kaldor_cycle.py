"""
Kaldor (1940) Nonlinear Business Cycle Model
==============================================

Endogenous business cycles from sigmoid investment function.
Discrete-time version from Bischi et al (2001).

Equations:
    Y_t = Y_{t-1} + alpha * (I_{t-1} - S_{t-1})
    K_t = (1-delta) * K_{t-1} + I_{t-1}
    S_t = sigma * Y_t
    I_t = sigma*Y_E + gamma*(sigma*Y_E/delta - K_t) + arctan(Y_t - Y_E)

Reference: Kaldor (1940), Bischi et al (2001), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class KaldorCycle(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'investment': 'I',
    }

    def __init__(
        self,
        alpha: float = 1.2,
        delta: float = 0.2,
        sigma: float = 0.4,
        Y_E: float = 10.0,
        gamma: float = 0.6,
    ):
        super().__init__(
            name="Kaldor Cycle",
            description="Nonlinear endogenous business cycle (Kaldor 1940 / Bischi 2001)"
        )
        self.set_parameter('alpha', alpha)
        self.set_parameter('delta', delta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('Y_E', Y_E)
        self.set_parameter('gamma', gamma)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'Output'), ('K', 'Capital stock'),
            ('S', 'Saving'), ('I', 'Investment'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _investment(self, Y: float, K: float) -> float:
        p = self.parameters
        normal_K = p['sigma'] * p['Y_E'] / p['delta']
        return p['sigma'] * p['Y_E'] + p['gamma'] * (normal_K - K) + np.arctan(Y - p['Y_E'])

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Kaldor Cycle", tradition="Kaleckian",
            source_reference="Kaldor (1940), Bischi et al. (2001)",
            has_inventory=True,
            equations=[
                ModelEquation("K.1", r"Y_t = Y_{t-1} + \alpha(I_{t-1} - S_{t-1})", "Output adjustment", ["Y","I","S"]),
                ModelEquation("K.2", r"K_t = (1-\delta)K_{t-1} + I_{t-1}", "Capital accumulation", ["K","I"]),
                ModelEquation("K.3", r"S_t = \sigma Y_t", "Linear saving", ["S","Y"]),
                ModelEquation("K.4", r"I_t = \sigma Y^E + \gamma(\sigma Y^E/\delta - K_t) + \arctan(Y_t - Y^E)", "Sigmoid investment", ["I","Y","K"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'inventory_adjustment'],
        )

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        Y_star = p['Y_E']
        K_star = p['sigma'] * Y_star / p['delta']
        S_star = p['sigma'] * Y_star
        I_star = S_star
        return {'Y': Y_star, 'K': K_star, 'S': S_star, 'I': I_star}

    def detect_cycle(self, data: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        if data is None:
            data = self.results
        Y = data['Y'].values
        # Skip transient
        Y_late = Y[len(Y) // 2:]
        amplitude = (Y_late.max() - Y_late.min()) / 2
        # Estimate period via zero-crossings of demeaned series
        Y_centered = Y_late - Y_late.mean()
        crossings = np.where(np.diff(np.sign(Y_centered)))[0]
        if len(crossings) >= 2:
            period = 2 * np.mean(np.diff(crossings))
        else:
            period = float('inf')
        return {'amplitude': amplitude, 'period': period}

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        Y = np.zeros(periods)
        K = np.zeros(periods)
        S = np.zeros(periods)
        I = np.zeros(periods)

        Y[0] = kwargs.get('Y0', 1.0)
        K[0] = kwargs.get('K0', 1.0)
        S[0] = p['sigma'] * Y[0]
        I[0] = self._investment(Y[0], K[0])

        for t in range(1, periods):
            Y[t] = Y[t - 1] + p['alpha'] * (I[t - 1] - S[t - 1])
            K[t] = (1 - p['delta']) * K[t - 1] + I[t - 1]
            S[t] = p['sigma'] * Y[t]
            I[t] = self._investment(Y[t], K[t])

        self.results = pd.DataFrame({'Y': Y, 'K': K, 'S': S, 'I': I})
        self.results.index.name = 'period'
        return self.results
