"""
Conflict Inflation Model
==========================

Workers and firms have conflicting real wage targets.
When omega_w > omega_f, inflation accelerates.

Equations:
    omega_w = omega_w0 + omega_w1 * e    (workers' target wage share)
    omega_f = 1 / (1 + mu)               (firms' target wage share)
    dp = theta_w * (omega_w - omega) + theta_f * (omega_f - omega)
    omega evolves toward weighted average of targets

NAIRU: employment rate where omega_w(e) = omega_f

Reference: Rowthorn (1977), Lavoie (2014), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class ConflictInflation(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': None, 'employment': 'e', 'inflation': 'pi',
        'interest_rate': None, 'distribution': 'omega',
    }

    def __init__(
        self,
        omega_w0: float = 0.2,
        omega_w1: float = 0.5,
        markup: float = 0.3,
        theta_w: float = 0.5,
        theta_f: float = 0.5,
        e0: float = 0.9,
    ):
        super().__init__(
            name="Conflict Inflation",
            description="Wage-price spiral from conflicting claims (Rowthorn 1977)"
        )
        self.set_parameter('omega_w0', omega_w0)
        self.set_parameter('omega_w1', omega_w1)
        self.set_parameter('markup', markup)
        self.set_parameter('theta_w', theta_w)
        self.set_parameter('theta_f', theta_f)
        self.set_parameter('e0', e0)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('omega', 'Actual wage share'), ('pi', 'Inflation rate'),
            ('e', 'Employment rate'), ('omega_w', 'Workers target wage share'),
            ('omega_f', 'Firms target wage share'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _workers_target(self, e: float) -> float:
        p = self.parameters
        return p['omega_w0'] + p['omega_w1'] * e

    def _firms_target(self) -> float:
        return 1.0 / (1 + self.parameters['markup'])

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Conflict Inflation", tradition="Kaleckian",
            source_reference="Rowthorn (1977), Lavoie (2014) Ch. 8",
            has_prices=True,
            equations=[
                ModelEquation("CI.1", r"\omega_w = \omega_{w0} + \omega_{w1} e", "Workers' target wage share", ["omega_w","e"]),
                ModelEquation("CI.2", r"\omega_f = 1/(1+\mu)", "Firms' target wage share", ["omega_f"]),
                ModelEquation("CI.3", r"\pi = \theta_w(\omega_w - \omega) + \theta_f(\omega_f - \omega)", "Inflation from conflicting claims", ["pi","omega_w","omega_f","omega"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['competing_claims', 'class_saving'],
        )

    def get_steady_state(self) -> Dict[str, float]:
        e_star = self.nairu()
        omega_f = self._firms_target()
        return {'e': e_star, 'omega': omega_f, 'pi': 0.0, 'omega_w': omega_f, 'omega_f': omega_f}

    def nairu(self) -> float:
        p = self.parameters
        omega_f = self._firms_target()
        return (omega_f - p['omega_w0']) / p['omega_w1']

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters

        e = np.full(periods, p['e0'])
        if 'e_path' in kwargs:
            e = kwargs['e_path'][:periods]

        omega_f = self._firms_target()
        omega = np.zeros(periods)
        pi = np.zeros(periods)
        omega_w_arr = np.zeros(periods)

        omega[0] = kwargs.get('omega0', omega_f)

        for t in range(periods):
            omega_w = self._workers_target(e[t])
            omega_w_arr[t] = omega_w
            # Inflation from conflicting claims
            pi[t] = p['theta_w'] * (omega_w - omega[t]) + p['theta_f'] * (omega_f - omega[t])
            if t < periods - 1:
                omega[t + 1] = omega[t] + (p['theta_w'] * (omega_w - omega[t]) + p['theta_f'] * (omega_f - omega[t])) * 0.1

        self.results = pd.DataFrame({
            'omega': omega, 'pi': pi, 'e': e,
            'omega_w': omega_w_arr, 'omega_f': np.full(periods, omega_f),
        })
        self.results.index.name = 'period'
        return self.results
