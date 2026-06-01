"""
IS-LM-AS Model
=================

Neoclassical synthesis: IS-LM determines (Y, r) for given P,
AS curve determines P adjustment toward equilibrium.

IS: Y = C(Y-T) + I(r) + G
LM: M/P = L(Y, r)
AS: P = P_e * (1 + mu) * F(u) where u = Y/Y_bar

Reference: Romer (2019), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class ISLMAS(MacroModel):

    tradition = "NK"
    OUTPUT_MAP = {
        'output': 'Y',
        'employment': None,
        'inflation': 'P',
        'interest_rate': 'r',
        'consumption': 'C',
        'investment': 'I',
        'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="IS-LM-AS",
            tradition="NK",
            source_reference="Romer (2019) Advanced Macroeconomics; DIY-Macro-Sim",
            has_prices=True,
            has_money=True,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=False,
            solution_method="nonlinear-solver",
            equations=[
                ModelEquation("IS",
                              r"Y = c_0 + c_1(Y-T) + I_0 - I_1 r + G",
                              "IS curve: goods market equilibrium", ["Y", "C", "I", "r"]),
                ModelEquation("LM",
                              r"M/P = kY - hr",
                              "LM curve: money market equilibrium", ["Y", "r", "P"]),
                ModelEquation("AS",
                              r"P = (1+\mu)(Y/\bar{Y})",
                              "Aggregate supply: price level proportional to capacity utilisation",
                              ["P", "Y"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'exogenous_money', 'central_bank'],
        )

    def __init__(self, c0=20, c1=0.6, I0=30, I1=200, G=50, T=40,
                 M=1000, k=0.5, h=200, Y_bar=200, mu=0.1, alpha_p=0.5):
        super().__init__(name="IS-LM-AS", description="Neoclassical synthesis (Romer 2019)")
        for k_name, v in dict(c0=c0, c1=c1, I0=I0, I1=I1, G=G, T=T,
                              M=M, k_money=k, h_money=h, Y_bar=Y_bar,
                              mu=mu, alpha_p=alpha_p).items():
            self.set_parameter(k_name, v)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('Y','Output'), ('r','Interest rate'), ('P','Price level'),
                     ('C','Consumption'), ('I','Investment')]:
            self.add_variable(n, d, var_type='endogenous')

    def _solve_islm(self, P: float) -> tuple:
        p = self.parameters
        def system(x):
            Y, r = x
            C = p['c0'] + p['c1'] * (Y - p['T'])
            I = p['I0'] - p['I1'] * r
            IS = Y - C - I - p['G']
            LM = p['k_money'] * Y - p['h_money'] * r - p['M'] / P
            return [IS, LM]
        sol = fsolve(system, [150, 0.05], full_output=True)
        Y, r = sol[0]
        return Y, r

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        P = 1.0
        for _ in range(100):
            Y, r = self._solve_islm(P)
            P_new = (1 + p['mu']) * (Y / p['Y_bar'])
            if abs(P_new - P) < 1e-6:
                break
            P = P + p['alpha_p'] * (P_new - P)
        C = p['c0'] + p['c1'] * (Y - p['T'])
        I = p['I0'] - p['I1'] * r
        return {'Y': Y, 'r': r, 'P': P, 'C': C, 'I': I}

    def solve(self, periods: int = 50, **kwargs) -> pd.DataFrame:
        p = self.parameters
        P = kwargs.get('P0', 1.0)
        rows = []
        for t in range(periods):
            Y, r = self._solve_islm(P)
            C = p['c0'] + p['c1'] * (Y - p['T'])
            I = p['I0'] - p['I1'] * r
            P_target = (1 + p['mu']) * (Y / p['Y_bar'])
            rows.append({'Y': Y, 'r': r, 'P': P, 'C': C, 'I': I})
            P = P + p['alpha_p'] * (P_target - P)
        self.results = pd.DataFrame(rows)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("IS-LM-AS Model")
    print("=" * 70)
    m = ISLMAS()
    ss = m.get_steady_state()
    print(f"SS: Y={ss['Y']:.1f}, r={ss['r']:.4f}, P={ss['P']:.3f}")
    r = m.solve(periods=30)
    print(f"Final: Y={r.iloc[-1]['Y']:.1f}, r={r.iloc[-1]['r']:.4f}")

    print("\n--- Fiscal expansion G+10 ---")
    m2 = ISLMAS(G=60)
    r2 = m2.solve(periods=30)
    print(f"New SS: Y={r2.iloc[-1]['Y']:.1f}, r={r2.iloc[-1]['r']:.4f}, P={r2.iloc[-1]['P']:.3f}")
    print("IS-LM-AS test complete!")
