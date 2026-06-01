"""
Open Kaleckian Model (Blecker 2011)
=====================================

Extends Bhaduri-Marglin with international trade.
Net exports depend on competitiveness (unit labour costs) and demand.

u* = (g_0 + g_2*h + x_0 + x_1*e*h) / ((s_W + (s_Pi-s_W)*h)/v - g_1 + m)

Key result: open economy more likely profit-led due to competitiveness channel.

Reference: Blecker (2011), Lavoie (2014) Ch 7
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class OpenKaleckian(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'u', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Open Kaleckian",
            tradition="Kaleckian",
            source_reference="Blecker (2011); Lavoie (2014) Post-Keynesian Economics, Chapter 7",
            has_prices=False,
            has_money=False,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=True,
            solution_method="analytical-plus-simulation",
            equations=[
                ModelEquation("OK.1",
                              r"u^* = \frac{g_0 + g_2 h + x_0 + x_1 e h}{(s_W + (s_\Pi - s_W)h)/v - g_1 + m}",
                              "Equilibrium utilisation: open-economy extension of Bhaduri-Marglin",
                              ["u"]),
                ModelEquation("OK.2", r"NX = x_0 + x_1 e h - m u",
                              "Net exports: competitiveness term (e*h) minus import leakage", ["nx", "u"]),
                ModelEquation("OK.3", r"g_B = (\varepsilon_x / \xi_m) \hat{z}",
                              "Thirlwall's law: BOP-constrained growth rate", ["g"]),
                ModelEquation("OK.4",
                              r"g_B^{ext} = [(1+\eta+\psi)\hat{q} + \varepsilon_x \hat{z}] / \xi_m",
                              "Extended Thirlwall with real exchange rate change q_hat",
                              ["g"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'class_saving', 'open_economy'],
        )

    def __init__(self, g_0=0.02, g_1=0.10, g_2=0.10, s_W=0.3, s_Pi=0.9,
                 h=0.3, v=3.0, m=0.15, x_0=0.10, x_1=0.20, e=1.0,
                 epsilon_x=1.5, xi_m=1.8, z_growth=0.03):
        super().__init__(name="Open Kaleckian", description="Open economy Kaleckian (Blecker 2011)")
        for k, val in locals().items():
            if k != 'self':
                self.set_parameter(k, val)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('u','Utilisation'), ('g','Growth'), ('r','Profit rate'),
                     ('nx','Net exports'), ('s','Saving')]:
            self.add_variable(n, d, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        num = p['g_0'] + p['g_2'] * p['h'] + p['x_0'] + p['x_1'] * p['e'] * p['h']
        denom = (p['s_W'] + (p['s_Pi'] - p['s_W']) * p['h']) / p['v'] - p['g_1'] + p['m']
        u = num / denom
        r = p['h'] * u / p['v']
        g = p['g_0'] + p['g_1'] * u + p['g_2'] * p['h']
        nx = p['x_0'] + p['x_1'] * p['e'] * p['h'] - p['m'] * u
        return {'u': u, 'g': g, 'r': r, 'nx': nx}

    def classify_regime(self) -> Tuple[str, str]:
        p = self.parameters
        denom = (p['s_W'] + (p['s_Pi'] - p['s_W']) * p['h']) / p['v'] - p['g_1'] + p['m']
        # Closed economy component
        closed_effect = p['g_2'] * (p['s_W'] / p['v'] - p['g_1']) - p['g_0'] * (p['s_Pi'] - p['s_W']) / p['v']
        # Open economy component (competitiveness)
        open_effect = p['x_1'] * p['e'] * denom + (p['x_0'] + p['x_1'] * p['e'] * p['h']) * (-(p['s_Pi'] - p['s_W']) / p['v'])
        total = closed_effect + open_effect
        domestic = "wage-led" if closed_effect < 0 else "profit-led"
        total_regime = "wage-led" if total < 0 else "profit-led"
        return domestic, total_regime

    def thirlwall_growth_rate(self) -> float:
        """BOP-constrained growth rate (Lavoie eq 7.42): g_B = (epsilon/xi) * z_hat."""
        p = self.parameters
        return (p['epsilon_x'] / p['xi_m']) * p['z_growth']

    def thirlwall_extended(self, q_hat: float = 0.0) -> float:
        """Extended Thirlwall with real exchange rate (Lavoie eq 7.43)."""
        p = self.parameters
        eta = -0.5
        psi = -0.8
        return ((1 + eta + psi) * q_hat + p['epsilon_x'] * p['z_growth']) / p['xi_m']

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        ss = self.get_steady_state()
        g_B = self.thirlwall_growth_rate()
        data = {k: [v] * periods for k, v in ss.items()}
        data['g_thirlwall'] = [g_B] * periods
        self.results = pd.DataFrame(data)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Open Kaleckian Model (Blecker 2011)")
    print("=" * 70)
    m = OpenKaleckian()
    ss = m.get_steady_state()
    dom, total = m.classify_regime()
    print(f"SS: u={ss['u']:.4f}, g={ss['g']:.4f}, NX={ss['nx']:.4f}")
    print(f"Domestic regime: {dom}, Total regime: {total}")

    m_closed = OpenKaleckian(m=0, x_0=0, x_1=0)
    dom_c, tot_c = m_closed.classify_regime()
    print(f"Closed economy: {dom_c} → Open economy: {total}")
    print("Open Kaleckian test complete!")
