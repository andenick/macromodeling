"""
Model DIS - Disequilibrium (Inventories)
==========================================

Godley & Lavoie (2012) Chapter 9.
Full implementation with pricing block, banking sector, and real terms.

Key features:
- Firms hold inventories as buffer stock
- Production based on expected sales + inventory adjustment
- Pricing with cost-plus markup over NHUC (normal historic unit cost)
- Bank sector: loans finance inventories, interest spread
- Consumption based on expected real Haig-Simons disposable income

Equations: 9.1-9.28 from GL Appendix 9.1

Reference: Godley & Lavoie (2007), Chapter 9
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelDIS(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'N', 'inflation': 'P',
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'investment': None, 'wages': 'WB',
    }

    def __init__(
        self,
        alpha0: float = 15.0,
        alpha1: float = 0.8,
        alpha2: float = 0.1,
        theta: float = 0.2,
        gamma: float = 0.25,
        sigma_T: float = 0.15,
        sigma_N: float = 0.15,
        phi: float = 0.3,
        r_l: float = 0.04,
        add: float = 0.02,
        eps_e: float = 0.75,
        G: float = 20.0,
        W: float = 1.0,
        PR: float = 1.0,
    ):
        super().__init__(name="Model DIS", description="Disequilibrium/Inventories (GL Ch 9)")
        self.set_parameter('alpha0', alpha0)
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('theta', theta)
        self.set_parameter('gamma', gamma)
        self.set_parameter('sigma_T', sigma_T)
        self.set_parameter('sigma_N', sigma_N)
        self.set_parameter('phi', phi)
        self.set_parameter('r_l', r_l)
        self.set_parameter('add', add)
        self.set_parameter('eps_e', eps_e)
        self.G_value = G
        self.set_parameter('W', W)
        self.set_parameter('PR', PR)
        self.setup_model()

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model DIS", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 9",
            has_prices=True, has_money=True, has_inventory=True,
            solution_method="gauss-seidel",
            equations=[
                ModelEquation("9.1", r"s^e = \epsilon s_{-1} + (1-\epsilon) s^e_{-1}", "Expected sales (adaptive)", ["Se","S"]),
                ModelEquation("9.2", r"in^T = \sigma_T s^e", "Target inventories", ["INT","Se"]),
                ModelEquation("9.3", r"in^e = in_{-1}", "Expected inventories", ["INe","IN"]),
                ModelEquation("9.5", r"y = s^e + \gamma(in^T - in^e)", "Output decision", ["Y","Se","INT","INe"]),
                ModelEquation("9.8", r"UC = WB/y", "Unit cost", ["UC","WB","Y"]),
                ModelEquation("9.9", r"NHUC = (1-\sigma_N)UC + \sigma_N(1+r_l)UC_{-1}", "Normal historic unit cost", ["NHUC","UC"]),
                ModelEquation("9.10", r"p = (1+\varphi)NHUC", "Cost-plus pricing", ["P","NHUC"]),
                ModelEquation("9.14", r"L = IN \cdot UC", "Loan = inventory financing", ["L","IN","UC"]),
                ModelEquation("9.17", r"F_b = r_l L_{-1} - r_m M_{-1}", "Bank profits", ["Fb"]),
                ModelEquation("9.21", r"YD = WB + F + F_b + r_m M_{-1}", "Disposable income", ["YD","WB","F","Fb"]),
                ModelEquation("9.27", r"c = \alpha_0/p + \alpha_1 yd^e_r + \alpha_2 m_{h-1}/p", "Real consumption", ["C"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'inventory_adjustment', 'markup_pricing', 'credit_rationing', 'govt_budget'],
        )

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'Real output'), ('S', 'Real sales'), ('Se', 'Expected real sales'),
            ('C', 'Real consumption'), ('N', 'Employment'),
            ('WB', 'Nominal wage bill'), ('YD', 'Nominal disposable income'),
            ('T', 'Taxes'), ('IN', 'Real inventories'), ('INn', 'Nominal inventories'),
            ('INe', 'Expected real inventories'), ('INT', 'Target real inventories'),
            ('H_h', 'Household wealth'), ('H_s', 'Government debt'),
            ('P', 'Price level'), ('UC', 'Unit cost'),
            ('NHUC', 'Normal historic unit cost'),
            ('F', 'Firm profits'), ('Fb', 'Bank profits'),
            ('YDr', 'Real disposable income'), ('YDr_e', 'Expected real disp income'),
            ('L', 'Bank loans'), ('M', 'Deposits'),
            ('r_m', 'Deposit rate'), ('Sn', 'Nominal sales'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha0, alpha1, alpha2 = p['alpha0'], p['alpha1'], p['alpha2']
        theta, gamma, sigma_T = p['theta'], p['gamma'], p['sigma_T']
        sigma_N, phi = p['sigma_N'], p['phi']
        G = self.G_value
        W, PR = p['W'], p['PR']
        r_l = p['r_l']
        r_m = r_l - p['add']

        n = periods
        Y = np.zeros(n); S = np.zeros(n); Se = np.zeros(n)
        C = np.zeros(n); N = np.zeros(n)
        WB = np.zeros(n); YD = np.zeros(n); T = np.zeros(n)
        IN = np.zeros(n); INn = np.zeros(n)
        INe = np.zeros(n); INT = np.zeros(n)
        H_h = np.zeros(n); H_s = np.zeros(n)
        P = np.ones(n); UC = np.ones(n); NHUC = np.ones(n)
        F = np.zeros(n); Fb = np.zeros(n)
        YDr = np.zeros(n); YDr_e = np.zeros(n)
        L = np.zeros(n); M = np.zeros(n)
        Sn = np.zeros(n)

        # Initial conditions
        UC[0] = W / PR
        NHUC[0] = UC[0]
        P[0] = (1 + phi) * NHUC[0]
        Se[0] = G / (1 - alpha1 * (1 - theta))
        Y[0] = Se[0]
        S[0] = Se[0]
        Sn[0] = S[0] * P[0]

        for t in range(1, n):
            # Expected sales (eq 9.1): adaptive expectations
            Se[t] = p['eps_e'] * S[t-1] + (1 - p['eps_e']) * Se[t-1]

            # Inventory targets (eqs 9.2-9.4)
            INe[t] = IN[t-1]
            INT[t] = sigma_T * Se[t]

            # Output (eq 9.5)
            Y[t] = Se[t] + gamma * (INT[t] - INe[t])
            Y[t] = max(Y[t], 0.1)

            # Employment and wage bill (eqs 9.6-9.7)
            N[t] = Y[t] / PR
            WB[t] = W * N[t]

            # Unit cost (eq 9.8)
            UC[t] = WB[t] / Y[t] if Y[t] > 0 else UC[t-1]

            # Normal historic unit cost (eq 9.9): weighted average of current and lagged
            NHUC[t] = (1 - sigma_N) * UC[t] + sigma_N * (1 + r_l) * UC[t-1]

            # Price (eq 9.10): markup over NHUC
            P[t] = (1 + phi) * NHUC[t]

            # Nominal sales value
            Sn[t] = S[t-1] * P[t] if t == 1 else S[t] * P[t]

            # Nominal inventories (eq 9.12)
            INn[t] = IN[t-1] * UC[t]

            # Bank loans = inventory financing (eq 9.14)
            L[t] = INn[t]

            # Bank profits (eq 9.17): interest spread
            Fb[t] = r_l * L[t-1] - r_m * M[t-1]

            # Firm profits (eq 9.18): sales - costs - interest
            S_nominal = S[t-1] * P[t]  # preliminary
            F[t] = S_nominal - WB[t] + (INn[t] - INn[t-1]) - r_l * INn[t-1]

            # Taxes (eq 9.19)
            T[t] = theta * (F[t] + WB[t] + r_m * M[t-1] + Fb[t])

            # Disposable income (eq 9.21): wages + profits + bank profits + deposit interest
            YD[t] = WB[t] + F[t] + Fb[t] + r_m * M[t-1]

            # Real disposable income (eq 9.25)
            YDr[t] = YD[t] / P[t]

            # Expected real disposable income (eq 9.26)
            YDr_e[t] = YDr[t-1]

            H_lag = H_h[t-1]

            # Real consumption (eq 9.27)
            C[t] = alpha0 / P[t] + alpha1 * YDr_e[t] + alpha2 * H_lag / P[t]
            C[t] = max(C[t], 0.1)

            # Real sales (eq 9.28)
            S[t] = C[t] + G / P[t]

            # Nominal sales update
            Sn[t] = S[t] * P[t]

            # Real inventories (eq 9.29)
            IN[t] = IN[t-1] + Y[t] - S[t]
            INn[t] = IN[t] * UC[t]

            # Update loan to match inventories
            L[t] = INn[t]

            # Deposit = loan (eq 9.15)
            M[t] = L[t]

            # Household wealth
            H_h[t] = H_lag + YD[t] - (C[t] * P[t])
            H_s[t] = H_s[t-1] + G - T[t]

        self.results = pd.DataFrame({
            'Y': Y, 'S': S, 'Se': Se, 'C': C, 'N': N,
            'WB': WB, 'YD': YD, 'T': T,
            'IN': IN, 'INn': INn, 'INe': INe, 'INT': INT,
            'H_h': H_h, 'H_s': H_s,
            'P': P, 'UC': UC, 'NHUC': NHUC,
            'F': F, 'Fb': Fb,
            'YDr': YDr, 'YDr_e': YDr_e,
            'L': L, 'M': M,
            'r_m': np.full(n, r_m), 'Sn': Sn,
        })
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    model = ModelDIS()
    results = model.solve(periods=100)
    final = results.iloc[-1]
    print(f"DIS SS: Y={final['Y']:.2f}, S={final['S']:.2f}, P={final['P']:.4f}")
    print(f"  IN/S ratio: {final['IN']/final['S']:.3f} (target={model.parameters['sigma_T']})")
    print(f"  NHUC={final['NHUC']:.4f}, UC={final['UC']:.4f}")
