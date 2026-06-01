"""
Neo-Kaleckian Growth-Distribution Model
=========================================

Canonical post-Keynesian growth model following Lavoie (2014) Ch 6.
Extends Bhaduri-Marglin with debt dynamics and capacity adjustment.

Equations:
    g_s = s_Pi * r                    (Cambridge saving = investment)
    g_i = gamma_0 + gamma_u * u + gamma_r * r   (investment function)
    r = h * u / v                     (profit rate)
    u* = v * gamma_0 / (s_Pi * h - gamma_u * v - gamma_r * h)  (equilibrium utilisation)
    d_dot = g_i - s_Pi * r + i_d * d  (debt accumulation)

Reference: Lavoie (2014) Post-Keynesian Economics Ch 6
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class NeoKaleckian(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'u', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Neo-Kaleckian",
            tradition="Kaleckian",
            source_reference="Lavoie (2014) Post-Keynesian Economics, Chapter 6",
            has_prices=False,
            has_money=True,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=False,
            solution_method="analytical-plus-simulation",
            equations=[
                ModelEquation("NK.1", r"r = h \cdot u / v",
                              "Profit rate: profit share h, utilisation u, capital-output ratio v",
                              ["r", "u"]),
                ModelEquation("NK.2", r"g_i = \gamma_0 + \gamma_u u + \gamma_r r",
                              "Investment function: animal spirits + utilisation + profit-rate effects",
                              ["g_i", "u", "r"]),
                ModelEquation("NK.3", r"g_s = s_\Pi r",
                              "Cambridge saving equation: capitalists save fraction s_Pi of profits",
                              ["g_s", "r"]),
                ModelEquation("NK.4",
                              r"u^* = \frac{\gamma_0}{s_\Pi h/v - \gamma_u - \gamma_r h/v}",
                              "Goods-market equilibrium utilisation (Keynesian stability requires denominator > 0)",
                              ["u"]),
                ModelEquation("NK.5",
                              r"\dot{\gamma} = \phi_{harrod}(u - u_n)",
                              "Harrodian instability: animal spirits drift when u deviates from normal",
                              ["gamma"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'class_saving', 'financial_fragility'],
        )

    def __init__(self, gamma_0=0.03, gamma_u=0.05, gamma_r=0.05,
                 s_Pi=0.8, h=0.35, v=3.0, i_d=0.03,
                 phi_harrod=0.01, theta_un=0.005, u_n=0.75):
        super().__init__(name="Neo-Kaleckian", description="Canonical growth-distribution (Lavoie 2014)")
        for k, val in dict(gamma_0=gamma_0, gamma_u=gamma_u, gamma_r=gamma_r,
                           s_Pi=s_Pi, h=h, v=v, i_d=i_d,
                           phi_harrod=phi_harrod, theta_un=theta_un, u_n=u_n).items():
            self.set_parameter(k, val)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('u','Utilisation'), ('g','Growth'), ('r','Profit rate'),
                     ('g_s','Saving rate'), ('g_i','Investment rate'), ('d','Debt ratio'),
                     ('u_n','Normal utilisation'), ('gamma','Animal spirits')]:
            self.add_variable(n, d, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        denom = p['s_Pi'] * p['h'] / p['v'] - p['gamma_u'] - p['gamma_r'] * p['h'] / p['v']
        if denom <= 0:
            raise ValueError("Keynesian stability condition violated")
        u = p['gamma_0'] / denom
        r = p['h'] * u / p['v']
        g = p['s_Pi'] * r
        return {'u': u, 'g': g, 'r': r, 'g_s': g, 'g_i': g, 'd': 0}

    def classify_regime(self) -> str:
        p = self.parameters
        # du*/dh sign determines regime
        num = -(p['gamma_0'] * (p['s_Pi'] / p['v'] - p['gamma_r'] / p['v']))
        denom = (p['s_Pi'] * p['h'] / p['v'] - p['gamma_u'] - p['gamma_r'] * p['h'] / p['v']) ** 2
        return "wage-led" if num / denom < 0 else "profit-led"

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        """Solve with optional Harrodian instability (Lavoie eqs 6.33, 6.48A, 6.53)."""
        p = self.parameters
        dt = kwargs.get('dt', 1.0)
        harrodian = kwargs.get('harrodian', True)
        ss = self.get_steady_state()

        v_out = {n: np.zeros(periods) for n in ['u', 'g', 'r', 'g_s', 'g_i', 'd', 'u_n', 'gamma']}
        v_out['u'][0] = ss['u']; v_out['d'][0] = kwargs.get('d0', 0.0)
        v_out['u_n'][0] = p['u_n']; v_out['gamma'][0] = p['gamma_0']

        for t in range(periods):
            gamma_t = v_out['gamma'][t]
            u_n_t = v_out['u_n'][t]

            # Goods market equilibrium
            denom = p['s_Pi'] * p['h'] / p['v'] - p['gamma_u'] - p['gamma_r'] * p['h'] / p['v']
            if denom > 0:
                v_out['u'][t] = gamma_t / denom
            v_out['r'][t] = p['h'] * v_out['u'][t] / p['v']
            v_out['g_s'][t] = p['s_Pi'] * v_out['r'][t]
            v_out['g_i'][t] = gamma_t + p['gamma_u'] * v_out['u'][t] + p['gamma_r'] * v_out['r'][t]
            v_out['g'][t] = v_out['g_s'][t]

            if t < periods - 1:
                v_out['d'][t+1] = v_out['d'][t] + dt * (v_out['g_i'][t] - v_out['g_s'][t] + p['i_d'] * v_out['d'][t])

                if harrodian:
                    # Harrodian instability: animal spirits drift (eq 6.33)
                    gamma_new = gamma_t + dt * p['phi_harrod'] * (v_out['u'][t] - u_n_t)
                    v_out['gamma'][t+1] = max(min(gamma_new, 0.15), -0.05)
                    # Endogenous normal utilization (eq 6.53)
                    un_new = u_n_t + dt * p['theta_un'] * (v_out['u'][t] - u_n_t)
                    v_out['u_n'][t+1] = max(min(un_new, 1.5), 0.1)
                else:
                    v_out['gamma'][t+1] = gamma_t
                    v_out['u_n'][t+1] = u_n_t

        self.results = pd.DataFrame(v_out)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Neo-Kaleckian Growth-Distribution Model")
    print("=" * 70)
    m = NeoKaleckian()
    ss = m.get_steady_state()
    print(f"SS: u={ss['u']:.4f}, g={ss['g']:.4f}, r={ss['r']:.4f}")
    print(f"Regime: {m.classify_regime()}")
    m.solve(periods=50)
    print("Neo-Kaleckian test complete!")
