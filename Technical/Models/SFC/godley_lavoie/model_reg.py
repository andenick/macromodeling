"""
Model REG — Multi-Region SFC
================================

Godley & Lavoie (2012) Chapter 6.
Generalises OPEN model to N regions with inter-regional trade.
Each region has: households, government, central bank.

Reference: kennt/monetary-economics Chapter 6 Model REG.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelREG(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y_0', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C_0',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model REG",
            tradition="SFC",
            source_reference="Godley & Lavoie (2012) Monetary Economics, Chapter 6",
            has_prices=False,
            has_money=False,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=True,
            solution_method="iterative",
            equations=[
                ModelEquation("R.1", r"IM_i = \mu Y_i",
                              "Each region imports a fixed share of its own GDP", ["IM", "Y"]),
                ModelEquation("R.2", r"X_i = \sum_{j \neq i} \frac{1}{N-1} IM_j",
                              "Region i exports are equal shares of all other regions' imports",
                              ["X", "IM"]),
                ModelEquation("R.3", r"Y_i = C_i + G + X_i - IM_i",
                              "Regional GDP identity", ["Y", "C"]),
                ModelEquation("R.4", r"C_i = \alpha_1 YD_i + \alpha_2 H_{i,-1}",
                              "Consumption from current disposable income and past wealth",
                              ["C", "YD", "H"]),
                ModelEquation("R.5", r"H_i = H_{i,-1} + YD_i - C_i",
                              "Household wealth accumulation", ["H", "YD", "C"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'open_economy', 'govt_budget'],
        )

    def __init__(self, n_regions: int = 3, G: float = 20.0, theta: float = 0.2,
                 alpha1: float = 0.6, alpha2: float = 0.4, mu: float = 0.15):
        super().__init__(name="Model REG", description=f"Multi-region SFC ({n_regions} regions, GL Ch 6)")
        self.n_regions = n_regions
        for k, v in dict(G=G, theta=theta, alpha1=alpha1, alpha2=alpha2, mu=mu).items():
            self.set_parameter(k, v)
        self.setup_model()

    def setup_model(self) -> None:
        for i in range(self.n_regions):
            for n, d in [('Y','GDP'), ('C','Consumption'), ('YD','Disposable income'),
                         ('T','Taxes'), ('H','Wealth'), ('IM','Imports'), ('X','Exports')]:
                self.add_variable(f'{n}_{i}', f'{d} region {i}', var_type='endogenous')

    def solve(self, periods: int = 80, **kwargs) -> pd.DataFrame:
        p = self.parameters
        n = self.n_regions
        Y = np.zeros((periods, n)); C = np.zeros((periods, n))
        YD = np.zeros((periods, n)); T = np.zeros((periods, n))
        H = np.zeros((periods, n)); IM = np.zeros((periods, n))
        X = np.zeros((periods, n))

        # Equal trade shares: each region imports equally from all others
        trade_share = 1.0 / (n - 1) if n > 1 else 0

        for t in range(1, periods):
            for _ in range(100):
                old_Y = Y[t].copy()
                for i in range(n):
                    IM[t, i] = p['mu'] * Y[t, i]
                for i in range(n):
                    X[t, i] = sum(trade_share * IM[t, j] for j in range(n) if j != i)
                for i in range(n):
                    T[t, i] = p['theta'] * Y[t, i]
                    YD[t, i] = Y[t, i] - T[t, i]
                    C[t, i] = p['alpha1'] * YD[t, i] + p['alpha2'] * H[t-1, i]
                    Y[t, i] = C[t, i] + p['G'] + X[t, i] - IM[t, i]
                if np.max(np.abs(Y[t] - old_Y)) < 1e-8:
                    break
            for i in range(n):
                H[t, i] = H[t-1, i] + YD[t, i] - C[t, i]

        data = {}
        for i in range(n):
            data[f'Y_{i}'] = Y[:, i]
            data[f'C_{i}'] = C[:, i]
            data[f'YD_{i}'] = YD[:, i]
            data[f'H_{i}'] = H[:, i]
            data[f'IM_{i}'] = IM[:, i]
            data[f'X_{i}'] = X[:, i]
        self.results = pd.DataFrame(data)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Model REG — Multi-Region SFC (GL Chapter 6)")
    print("=" * 70)
    m = ModelREG(n_regions=3)
    r = m.solve(periods=80)
    f = r.iloc[-1]
    for i in range(3):
        print(f"Region {i}: Y={f[f'Y_{i}']:.1f}, C={f[f'C_{i}']:.1f}, "
              f"X-IM={f[f'X_{i}']-f[f'IM_{i}']:.3f}")
    print(f"Trade balanced: {abs(f['X_0']-f['IM_0']) < 0.5}")
    print("Model REG test complete!")
