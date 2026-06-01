"""
Model BMWK — BMW with Kaleckian Pricing
==========================================

Godley & Lavoie (2012) Chapter 7.
Extends BMW with separate propensities to consume out of wage income (alpha1w)
and interest income (alpha1r), reflecting Kaleckian class-based consumption.

Reference: kennt/monetary-economics Chapter 7 Model BMWK.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelBMWK(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'N', 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'investment': 'I', 'wages': 'WB',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model BMWK",
            tradition="SFC",
            source_reference="Godley & Lavoie (2012) Monetary Economics, Chapter 7",
            has_prices=False,
            has_money=True,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=False,
            solution_method="iterative",
            equations=[
                ModelEquation("7.1", r"Y = C + I",
                              "GDP identity", ["Y", "C", "I"]),
                ModelEquation("7.2", r"C = \alpha_0 + \alpha_{1w} WB + \alpha_{1r} R_l M_{-1} + \alpha_2 M_{-1}",
                              "Class-based consumption: separate propensities for wages vs. interest income",
                              ["C", "WB", "M"]),
                ModelEquation("7.3", r"I = \gamma (K^T - K_{-1}) + \delta K_{-1}",
                              "Investment adjusts capital toward target K^T = kappa * Y", ["I", "K"]),
                ModelEquation("7.4", r"WB = Y - R_l L_{-1} - \delta K_{-1}",
                              "Wage bill as residual after interest and depreciation", ["WB", "Y", "L", "K"]),
                ModelEquation("7.5", r"M_t = M_{-1} + Y_D - C",
                              "Deposit (household wealth) accumulation", ["M", "YD", "C"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'class_saving'],
        )

    def __init__(self, alpha0=25.0, alpha1w=0.75, alpha1r=0.50, alpha2=0.10,
                 delta=0.10, gamma=0.15, kappa=1.0, PR=1.0, Rl=0.04):
        super().__init__(name="Model BMWK", description="BMW with Kaleckian pricing (GL Ch 7)")
        for k, v in dict(alpha0=alpha0, alpha1w=alpha1w, alpha1r=alpha1r, alpha2=alpha2,
                         delta=delta, gamma=gamma, kappa=kappa, PR=PR, Rl=Rl).items():
            self.set_parameter(k, v)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('Y','GDP'), ('C','Consumption'), ('I','Investment'),
                     ('K','Capital'), ('WB','Wage bill'), ('YD','Disposable income'),
                     ('W','Wage rate'), ('N','Employment'), ('L','Loans'), ('M','Deposits')]:
            self.add_variable(n, d, var_type='endogenous')

    def solve(self, periods: int = 60, **kwargs) -> pd.DataFrame:
        p = self.parameters
        init_Y = kwargs.get('init_Y', 200.0)
        init_K = kwargs.get('init_K', 200.0)

        Y = np.zeros(periods); C = np.zeros(periods); I = np.zeros(periods)
        K = np.zeros(periods); WB = np.zeros(periods); YD = np.zeros(periods)
        W = np.zeros(periods); N = np.zeros(periods)
        L = np.zeros(periods); M = np.zeros(periods)

        K[0] = init_K; M[0] = init_K; L[0] = init_K; Y[0] = init_Y

        for t in range(1, periods):
            AF = p['delta'] * K[t-1]
            DA = AF
            Kt = p['kappa'] * Y[t-1]
            I[t] = p['gamma'] * (Kt - K[t-1]) + DA
            K[t] = K[t-1] + I[t] - DA
            L[t] = L[t-1] + I[t] - AF

            for _ in range(200):
                old_Y = Y[t]
                WB[t] = Y[t] - p['Rl'] * L[t-1] - AF
                N[t] = Y[t] / p['PR']
                W[t] = WB[t] / N[t] if N[t] > 0 else 0
                YD[t] = WB[t] + p['Rl'] * M[t-1]
                C[t] = p['alpha0'] + p['alpha1w'] * WB[t] + p['alpha1r'] * p['Rl'] * M[t-1] + p['alpha2'] * M[t-1]
                Y[t] = C[t] + I[t]
                if abs(Y[t] - old_Y) < 1e-6:
                    break

            M[t] = M[t-1] + YD[t] - C[t]

        self.results = pd.DataFrame({
            'Y': Y, 'C': C, 'I': I, 'K': K, 'WB': WB,
            'YD': YD, 'W': W, 'N': N, 'L': L, 'M': M,
        })
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Model BMWK — BMW with Kaleckian Pricing (GL Chapter 7)")
    print("=" * 70)
    m = ModelBMWK()
    r = m.solve(periods=60)
    f = r.iloc[-1]
    print(f"Final: Y={f['Y']:.1f}, C={f['C']:.1f}, W={f['W']:.3f}")
    print(f"GDP check: Y-C-I = {f['Y']-f['C']-f['I']:.4f}")
    print("Model BMWK test complete!")
