"""
Model DISINF — DIS with Inflation
====================================

Godley & Lavoie (2012) Chapter 9.
Extends Model DIS with price/wage dynamics. Competing claims inflation:
workers target real wage, firms target markup. Inflation emerges from conflict.

Reference: kennt/monetary-economics Chapter 9 Model DISINF1.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelDISINF(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'N', 'inflation': 'P',
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'wages': 'WB',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model DISINF",
            tradition="SFC",
            source_reference="Godley & Lavoie (2012) Monetary Economics, Chapter 9",
            has_prices=True,
            has_money=True,
            has_expectations=False,
            has_inventory=True,
            has_open_economy=False,
            solution_method="iterative",
            equations=[
                ModelEquation("9.1", r"W_t = W_{-1}(1 + \omega_3(\omega_0 - W_{-1}/P_{-1}))",
                              "Competing-claims wage: workers adjust wage toward real-wage target omega_0",
                              ["W", "P"]),
                ModelEquation("9.2", r"P = (1 + \phi) \cdot UC",
                              "Price level as markup phi on unit cost UC", ["P", "UC"]),
                ModelEquation("9.3", r"UC = WB / Y",
                              "Unit cost (unit labour cost with productivity = 1)", ["UC", "WB", "Y"]),
                ModelEquation("9.4", r"Y = S^e + \gamma_{inv}(IN^T - IN_{-1})",
                              "Output determined by expected sales plus inventory adjustment", ["Y", "IN"]),
                ModelEquation("9.5", r"\pi = (P - P_{-1}) / P_{-1}",
                              "Inflation rate", ["PI", "P"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'inventory_adjustment', 'markup_pricing', 'competing_claims', 'govt_budget'],
        )

    def __init__(self, alpha1=0.6, alpha2=0.4, theta=0.2, gamma_inv=0.15,
                 sigma_T=0.15, G=20.0, phi=0.25, omega_0=0.5, omega_3=0.1):
        super().__init__(name="Model DISINF", description="DIS with inflation (GL Ch 9)")
        for k, v in dict(alpha1=alpha1, alpha2=alpha2, theta=theta, gamma_inv=gamma_inv,
                         sigma_T=sigma_T, G=G, phi=phi, omega_0=omega_0, omega_3=omega_3).items():
            self.set_parameter(k, v)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('Y','Output'), ('S','Sales'), ('C','Consumption'),
                     ('N','Employment'), ('WB','Wage bill'), ('YD','Disposable income'),
                     ('T','Taxes'), ('IN','Inventories'), ('H','Household wealth'),
                     ('P','Price level'), ('W','Wage rate'), ('UC','Unit cost'),
                     ('PI','Inflation')]:
            self.add_variable(n, d, var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        Y = np.zeros(periods); S = np.zeros(periods); C = np.zeros(periods)
        N = np.zeros(periods); WB = np.zeros(periods); YD = np.zeros(periods)
        T = np.zeros(periods); IN = np.zeros(periods); H = np.zeros(periods)
        P = np.ones(periods); W = np.ones(periods); UC = np.ones(periods)
        PI = np.zeros(periods)

        for t in range(1, periods):
            Se = S[t-1] if t > 1 else p['G'] / (1 - p['alpha1'] * (1 - p['theta']))
            INT = p['sigma_T'] * Se
            Y[t] = Se + p['gamma_inv'] * (INT - IN[t-1])

            N[t] = Y[t]  # productivity = 1
            W[t] = W[t-1] * (1 + p['omega_3'] * (p['omega_0'] - W[t-1] / P[t-1]))
            WB[t] = W[t] * N[t]
            UC[t] = WB[t] / Y[t]
            P[t] = (1 + p['phi']) * UC[t]
            PI[t] = (P[t] - P[t-1]) / P[t-1] if P[t-1] > 0 else 0

            # Firm profits = sales revenue - wage costs - inventory valuation change
            Sn = (S[t-1] if t > 1 else Se) * P[t]
            F = Sn - WB[t] + (IN[t-1] * UC[t] - IN[t-1] * UC[t-1] if t > 1 else 0)
            T[t] = p['theta'] * (WB[t] + max(F, 0))
            YD[t] = WB[t] + max(F, 0) - T[t]

            C[t] = p['alpha1'] * YD[t] / P[t] + p['alpha2'] * H[t-1] / P[t]
            S[t] = C[t] + p['G']
            IN[t] = IN[t-1] + Y[t] - S[t]
            H[t] = H[t-1] + YD[t] - C[t] * P[t]

        self.results = pd.DataFrame({
            'Y': Y, 'S': S, 'C': C, 'N': N, 'WB': WB, 'YD': YD,
            'T': T, 'IN': IN, 'H': H, 'P': P, 'W': W, 'UC': UC, 'PI': PI,
        })
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Model DISINF — DIS with Inflation (GL Chapter 9)")
    print("=" * 70)
    m = ModelDISINF()
    r = m.solve(periods=100)
    f = r.iloc[-1]
    print(f"Final: Y={f['Y']:.2f}, P={f['P']:.3f}, PI={f['PI']*100:.2f}%")
    print(f"Real wage: W/P = {f['W']/f['P']:.3f} (target omega_0=0.5)")
    print("Model DISINF test complete!")
