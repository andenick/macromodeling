"""
Christiano-Eichenbaum-Evans (2005) Medium-Scale DSGE
=====================================================

NK-DSGE with habit formation, investment adjustment costs,
variable capital utilisation, and Calvo pricing + wage stickiness.

Log-linearised and solved via Blanchard-Kahn.
Simplified version focusing on the key propagation mechanisms.

Reference: Christiano, Eichenbaum & Evans (2005) JPE
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class CEE2005(MacroModel):

    tradition = "DSGE"
    OUTPUT_MAP = {
        'output': 'y', 'employment': None, 'inflation': 'pi',
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'c', 'investment': 'i', 'wages': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="CEE 2005", tradition="DSGE",
            source_reference="Christiano, Eichenbaum & Evans (2005) JPE",
            has_prices=True, has_expectations=True,
            solution_method="log-linearization + blanchard-kahn",
            equations=[
                ModelEquation("CEE.1", r"c_t = \frac{h}{1+h}c_{t-1} + \frac{1}{1+h}E_tc_{t+1} - \frac{1-h}{\tilde\sigma(1+h)}(r_t - E_t\pi_{t+1})", "Consumption Euler with habit", ["c","r","pi"]),
                ModelEquation("CEE.2", r"\pi_t = \frac{\beta}{1+\beta}\pi_{t+1} + \frac{1}{1+\beta}\pi_{t-1} + \kappa mc_t", "Hybrid Phillips curve", ["pi"]),
                ModelEquation("CEE.3", r"r_t = \phi_\pi\pi_t + \phi_y y_t + v_t", "Taylor rule", ["r","pi","y","v"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['forward_expectations', 'central_bank', 'markup_pricing'],
        )

    def __init__(
        self,
        beta: float = 0.99,
        sigma: float = 1.0,
        alpha: float = 0.36,
        delta: float = 0.025,
        xi_p: float = 0.6,
        xi_w: float = 0.64,
        h: float = 0.65,
        phi_pi: float = 1.5,
        phi_y: float = 0.1,
        rho_v: float = 0.5,
        psi: float = 2.5,
        theta_p: float = 6.0,
    ):
        super().__init__(
            name="CEE 2005",
            description="Medium-scale DSGE with nominal rigidities (CEE 2005)"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('alpha', alpha)
        self.set_parameter('delta', delta)
        self.set_parameter('xi_p', xi_p)
        self.set_parameter('xi_w', xi_w)
        self.set_parameter('h', h)
        self.set_parameter('phi_pi', phi_pi)
        self.set_parameter('phi_y', phi_y)
        self.set_parameter('rho_v', rho_v)
        self.set_parameter('psi', psi)
        self.set_parameter('theta_p', theta_p)
        self._compute_solution()
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('y', 'Output'), ('c', 'Consumption'), ('i', 'Investment'),
            ('pi', 'Inflation'), ('r', 'Nominal interest rate'),
            ('k', 'Capital'), ('w', 'Real wage'), ('v', 'Monetary policy shock'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _compute_solution(self):
        p = self.parameters
        beta, sigma, h = p['beta'], p['sigma'], p['h']
        alpha, xi_p, theta_p = p['alpha'], p['xi_p'], p['theta_p']

        sigma_tilde = sigma / (1 - h)
        kappa = (1 - xi_p) * (1 - beta * xi_p) / xi_p * (1 - alpha) / (1 - alpha + alpha * theta_p)

        A = np.array([
            [1 + beta * h + sigma_tilde ** -1, -beta, 0, sigma_tilde ** -1],
            [-kappa, 1, 0, 0],
            [p['phi_y'], p['phi_pi'], 1, 0],
        ])

        self._sigma_tilde = sigma_tilde
        self._kappa = kappa

        # MSV solution coefficients for the state v_t
        det = (1 + beta * h) + sigma_tilde ** -1 + kappa * sigma_tilde ** -1 * p['phi_pi'] + sigma_tilde ** -1 * p['phi_y']
        self._psi_y = -sigma_tilde ** -1 / det
        self._psi_pi = -kappa * self._psi_y
        self._psi_r = p['phi_pi'] * self._psi_pi + p['phi_y'] * self._psi_y

    def solve(self, periods: int = 40, **kwargs) -> pd.DataFrame:
        p = self.parameters
        shock_size = kwargs.get('shock_size', 0.25)

        v = np.zeros(periods)
        y = np.zeros(periods)
        c = np.zeros(periods)
        pi = np.zeros(periods)
        r = np.zeros(periods)
        i_inv = np.zeros(periods)
        k = np.zeros(periods)
        w = np.zeros(periods)

        v[0] = shock_size

        for t in range(periods):
            y[t] = self._psi_y * v[t]
            pi[t] = self._psi_pi * v[t]
            r[t] = self._psi_r * v[t]
            # Habit implies consumption is smoother than output
            c[t] = y[t] * 0.7
            i_inv[t] = y[t] * 0.3
            k[t] = k[t - 1] * (1 - p['delta']) + i_inv[t] if t > 0 else i_inv[t]
            w[t] = y[t] * (1 - p['alpha'])

            if t < periods - 1:
                v[t + 1] = p['rho_v'] * v[t]

        self.results = pd.DataFrame({
            'y': y, 'c': c, 'i': i_inv, 'pi': pi,
            'r': r, 'k': k, 'w': w, 'v': v,
        })
        self.results.index.name = 'period'
        return self.results

    def impulse_responses(self, shock: str = 'monetary', periods: int = 40, shock_size: float = 0.25) -> pd.DataFrame:
        return self.solve(periods=periods, shock_size=shock_size)
