"""
New Keynesian Model with Capital
==================================

Extends the basic 3-equation NK with endogenous capital accumulation.
Based on Fernandez-Villaverde & Rubio-Ramirez formulation.

Equations (log-linearised):
    IS:  y_t = E[y_{t+1}] - sigma^{-1}(i_t - E[pi_{t+1}]) + ...
    Phillips: pi_t = beta*E[pi_{t+1}] + kappa*mc_t
    Taylor: i_t = phi_pi*pi_t + phi_y*y_t + v_t
    Capital: k_{t+1} = (1-delta)*k_t + delta*inv_t
    Investment: q_t = beta*(1-delta)*E[q_{t+1}] + (1-beta*(1-delta))*E[rk_{t+1}]
    MC: mc_t = alpha*rk_t + (1-alpha)*w_t

Reference: econpizza dsge.yml, Fernandez-Villaverde & Rubio-Ramirez
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class NKCapital(MacroModel):

    tradition = "DSGE"
    OUTPUT_MAP = {
        'output': 'y', 'employment': None, 'inflation': 'pi',
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'c', 'investment': 'inv', 'wages': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="NK with Capital",
            tradition="DSGE",
            source_reference="Fernandez-Villaverde & Rubio-Ramirez; econpizza dsge.yml",
            has_prices=True,
            has_money=False,
            has_expectations=True,
            has_inventory=False,
            has_open_economy=False,
            solution_method="log-linearisation",
            equations=[
                ModelEquation("NK-K.1",
                              r"y_t = E_t y_{t+1} - \sigma^{-1}(i_t - E_t\pi_{t+1})",
                              "Dynamic IS curve", ["y", "pi", "r"]),
                ModelEquation("NK-K.2",
                              r"\pi_t = \beta E_t \pi_{t+1} + \kappa \cdot mc_t",
                              "New Keynesian Phillips curve", ["pi"]),
                ModelEquation("NK-K.3",
                              r"i_t = \phi_\pi \pi_t + \phi_y y_t + v_t",
                              "Taylor rule", ["r", "pi", "y"]),
                ModelEquation("NK-K.4",
                              r"k_{t+1} = (1-\delta) k_t + \delta \cdot inv_t",
                              "Capital accumulation", ["k", "inv"]),
                ModelEquation("NK-K.5",
                              r"mc_t = \alpha \cdot rk_t + (1-\alpha) w_t",
                              "Marginal cost from capital and labour", ["rk", "w"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['forward_expectations', 'central_bank', 'markup_pricing', 'supply_determined'],
        )

    def __init__(
        self,
        beta: float = 0.99,
        sigma: float = 1.0,
        alpha: float = 0.33,
        delta: float = 0.025,
        kappa: float = 0.1,
        phi_pi: float = 1.5,
        phi_y: float = 0.1,
        rho_v: float = 0.5,
        rho_a: float = 0.9,
    ):
        super().__init__(
            name="NK with Capital",
            description="New Keynesian with endogenous capital (FV-RR)"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('alpha', alpha)
        self.set_parameter('delta', delta)
        self.set_parameter('kappa', kappa)
        self.set_parameter('phi_pi', phi_pi)
        self.set_parameter('phi_y', phi_y)
        self.set_parameter('rho_v', rho_v)
        self.set_parameter('rho_a', rho_a)
        self._compute_solution()
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('y', 'Output'), ('c', 'Consumption'), ('inv', 'Investment'),
            ('k', 'Capital'), ('pi', 'Inflation'), ('r', 'Nominal rate'),
            ('rk', 'Return to capital'), ('w', 'Real wage'), ('v', 'MP shock'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _compute_solution(self):
        p = self.parameters
        # Reduced-form coefficients for monetary shock
        denom = 1 + p['kappa'] / p['sigma'] * p['phi_pi'] + p['phi_y'] / p['sigma']
        self._c_y = -1.0 / (p['sigma'] * denom)
        self._c_pi = -p['kappa'] * self._c_y
        self._c_r = p['phi_pi'] * self._c_pi + p['phi_y'] * self._c_y

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        rk_ss = 1 / p['beta'] - (1 - p['delta'])
        KY = p['alpha'] / rk_ss
        IY = p['delta'] * KY
        CY = 1 - IY
        return {
            'rk': rk_ss, 'KY': KY, 'IY': IY, 'CY': CY,
            'Y': 1.0, 'K': KY, 'C': CY, 'I': IY,
        }

    def solve(self, periods: int = 40, **kwargs) -> pd.DataFrame:
        p = self.parameters
        shock_size = kwargs.get('shock_size', 0.25)
        ss = self.get_steady_state()

        v = np.zeros(periods)
        y = np.zeros(periods)
        c = np.zeros(periods)
        inv = np.zeros(periods)
        k = np.zeros(periods)
        pi = np.zeros(periods)
        r = np.zeros(periods)
        rk = np.zeros(periods)
        w = np.zeros(periods)

        v[0] = shock_size

        for t in range(periods):
            y[t] = self._c_y * v[t]
            pi[t] = self._c_pi * v[t]
            r[t] = self._c_r * v[t]

            c[t] = ss['CY'] * y[t]
            inv[t] = y[t] - c[t]
            rk[t] = p['alpha'] * y[t]
            w[t] = (1 - p['alpha']) * y[t]

            if t > 0:
                k[t] = (1 - p['delta']) * k[t - 1] + p['delta'] * inv[t]
            else:
                k[t] = p['delta'] * inv[t]

            if t < periods - 1:
                v[t + 1] = p['rho_v'] * v[t]

        self.results = pd.DataFrame({
            'y': y, 'c': c, 'inv': inv, 'k': k,
            'pi': pi, 'r': r, 'rk': rk, 'w': w, 'v': v,
        })
        self.results.index.name = 'period'
        return self.results
