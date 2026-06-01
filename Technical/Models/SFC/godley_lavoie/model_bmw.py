"""
Model BMW - Banks, Money, Wages
================================

Godley & Lavoie (2012) Chapter 7.
First GL model with bank credit creation. Firms borrow from banks to
finance investment. Banks create deposits when they make loans.

Sectors: Households, Firms, Banks
Stocks: Capital (K), Bank loans (L), Bank deposits (M)
Key mechanism: Investment financed by bank loans, not prior saving.

Reference: kennt/monetary-economics Chapter 7 Model BMW.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelBMW(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'N', 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'investment': 'I', 'wages': 'WB',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model BMW", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 7",
            has_money=True,
            equations=[
                ModelEquation("7.5", r"Y = C + I", "GDP identity", ["Y","C","I"]),
                ModelEquation("7.6", r"WB = Y - r_l L_{-1} - \delta K_{-1}", "Wage bill", ["WB","Y"]),
                ModelEquation("7.9", r"YD = WB + r_m M_{-1}", "Disposable income", ["YD","WB"]),
                ModelEquation("7.16", r"C = \alpha_0 + \alpha_1 YD + \alpha_2 M_{-1}", "Consumption", ["C","YD"]),
                ModelEquation("7.20", r"I = \gamma(K^T - K_{-1}) + DA", "Investment", ["I","K"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'govt_budget'],
        )

    def __init__(
        self,
        alpha0: float = 25.0,
        alpha1: float = 0.75,
        alpha2: float = 0.10,
        delta: float = 0.10,
        gamma: float = 0.15,
        kappa: float = 1.0,
        PR: float = 1.0,
        Rl: float = 0.04,
    ):
        super().__init__(name="Model BMW", description="Banks, Money, Wages (GL Ch 7)")
        self.set_parameter('alpha0', alpha0)
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('delta', delta)
        self.set_parameter('gamma', gamma)
        self.set_parameter('kappa', kappa)
        self.set_parameter('PR', PR)
        self.set_parameter('Rl', Rl)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'GDP'), ('C', 'Consumption'), ('I', 'Investment'),
            ('K', 'Capital stock'), ('Kt', 'Target capital'),
            ('DA', 'Depreciation'), ('AF', 'Amortization funds'),
            ('WB', 'Wage bill'), ('YD', 'Disposable income'),
            ('W', 'Wage rate'), ('N', 'Employment'),
            ('L', 'Bank loans'), ('M', 'Bank deposits'),
            ('Rl_var', 'Loan interest rate'), ('Rm', 'Deposit interest rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha0, alpha1, alpha2 = p['alpha0'], p['alpha1'], p['alpha2']
        delta, gamma, kappa = p['delta'], p['gamma'], p['kappa']
        PR, Rl = p['PR'], p['Rl']

        init_Y = kwargs.get('init_Y', 200.0)
        init_K = kwargs.get('init_K', 200.0)
        init_M = kwargs.get('init_M', 200.0)
        init_L = kwargs.get('init_L', 200.0)

        Y = np.zeros(periods); C = np.zeros(periods); I = np.zeros(periods)
        K = np.zeros(periods); Kt = np.zeros(periods)
        DA = np.zeros(periods); AF = np.zeros(periods)
        WB = np.zeros(periods); YD = np.zeros(periods)
        W = np.zeros(periods); N = np.zeros(periods)
        L = np.zeros(periods); M = np.zeros(periods)

        K[0] = init_K; M[0] = init_M; L[0] = init_L; Y[0] = init_Y
        W[0] = 0.86; C[0] = init_Y - delta * init_K

        for t in range(1, periods):
            AF[t] = delta * K[t-1]
            DA[t] = delta * K[t-1]
            Kt[t] = kappa * Y[t-1]
            I[t] = gamma * (Kt[t] - K[t-1]) + DA[t]
            K[t] = K[t-1] + I[t] - DA[t]
            L[t] = L[t-1] + I[t] - AF[t]

            # GL eq 7.12: r_m = r_l (deposit rate = loan rate)
            Rm = Rl
            for _iter in range(200):
                # GL eq 9: YD = WB + r_m * M(-1)
                YD_new = WB[t] + Rm * M[t-1]
                C_new = alpha0 + alpha1 * YD_new + alpha2 * M[t-1]
                Y_new = C_new + I[t]
                N_new = Y_new / PR
                # GL eq 6: WB = Y - r_l * L(-1) - delta*K(-1)
                WB_new = Y_new - Rl * L[t-1] - AF[t]
                W_new = WB_new / N_new if N_new > 0 else 0

                if abs(Y_new - Y[t]) < 1e-6:
                    Y[t] = Y_new; C[t] = C_new; N[t] = N_new
                    WB[t] = WB_new; W[t] = W_new; YD[t] = YD_new
                    break
                Y[t] = Y_new; C[t] = C_new; N[t] = N_new
                WB[t] = WB_new; W[t] = W_new; YD[t] = YD_new

            M[t] = M[t-1] + YD[t] - C[t]

        self.results = pd.DataFrame({
            'Y': Y, 'C': C, 'I': I, 'K': K, 'Kt': Kt,
            'DA': DA, 'AF': AF, 'WB': WB, 'YD': YD,
            'W': W, 'N': N, 'L': L, 'M': M,
        })
        self.results.index.name = 'period'
        return self.results

    def check_accounting(self) -> pd.DataFrame:
        r = self.results
        checks = pd.DataFrame(index=r.index)
        checks['gdp_identity'] = r['Y'] - r['C'] - r['I']
        checks['loan_deposit_match'] = r['L'] - r['M']
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Model BMW — Banks, Money, Wages (GL Chapter 7)")
    print("=" * 70)

    model = ModelBMW()
    results = model.solve(periods=60)

    print(f"\nInitial: Y={results.loc[1,'Y']:.1f}, K={results.loc[1,'K']:.1f}, L={results.loc[1,'L']:.1f}")
    final = results.iloc[-1]
    print(f"Final:   Y={final['Y']:.1f}, K={final['K']:.1f}, L={final['L']:.1f}, W={final['W']:.3f}")

    checks = model.check_accounting()
    print(f"\nGDP identity max residual: {checks['gdp_identity'].abs().max():.2e}")

    print("\n--- Shock: increase alpha0 from 25 to 28 ---")
    model2 = ModelBMW(alpha0=28)
    results2 = model2.solve(periods=60)
    print(f"New steady state: Y={results2.iloc[-1]['Y']:.1f}, C={results2.iloc[-1]['C']:.1f}")

    print("\nModel BMW test complete!")
