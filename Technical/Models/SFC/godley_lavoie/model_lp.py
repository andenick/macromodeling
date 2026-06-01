"""
Model LP - Liquidity Preference Model
======================================

GL (2007) Chapter 5. Extends PC with long-term bonds, capital gains,
and a full 3-asset Tobin portfolio matrix.

Three financial assets: money (H), bills (B), long bonds (BL).
Portfolio allocation via Brainard-Tobin lambda matrix with
vertical, horizontal, and symmetry adding-up constraints.

Equations (5.1-5.24):
    5.1:  Y = C + G
    5.2:  YDr = Y - T + r_b * B_h(-1) + BL_h(-1)
    5.3:  T = theta * (Y + r_b * B_h(-1) + BL_h(-1))
    5.4:  V = V(-1) + (YDr - C) + CG
    5.5:  CG = dp_bL * BL_h(-1)
    5.6:  C = alpha1 * YDr_e + alpha2 * V(-1)
    5.7:  Ve = V(-1) + (YDr_e - C) + CG
    5.9A-5.11: 3-asset Tobin portfolio (lambda matrix)
    5.14: dBs = (G + r_b*Bs(-1) + BLs(-1)) - (T + r_b*Bcb(-1)) - dBLs*p_bL
    5.15: dHs = dBcb
    5.16: Bcb = Bs - Bh
    5.17: BLs = BLh
    5.18: ERr_bL = r_bL + chi * (p_bL_e - p_bL) / p_bL
    5.19: r_bL = 1 / p_bL
    5.22: YDr_e = YDr(-1)
    5.24: p_bL = p_bL_bar (exogenous)

Reference: Godley & Lavoie (2007), Chapter 5
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.sfc_model import SFCModel
from framework.solver import GaussSeidelSolver, simulate_model


class ModelLP(SFCModel):

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model LP", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 5",
            has_money=True, has_expectations=True,
            equations=[
                ModelEquation("5.2", r"YD_r = Y - T + r_b B_{h-1} + BL_{h-1}", "Regular disposable income", ["YDr"]),
                ModelEquation("5.6", r"C = \alpha_1 YD^e_r + \alpha_2 V_{-1}", "Consumption from expected income", ["C","YDr_e","V"]),
                ModelEquation("5.9A", r"[H_d, B_d, BL_d p_{bL}] = \Lambda V^e + ...", "3-asset Tobin portfolio", ["H_d","B_d","BL_d"]),
                ModelEquation("5.18", r"ERr_{bL} = r_{bL} + \chi(p^e_{bL} - p_{bL})/p_{bL}", "Expected return on bonds", ["ERr_bL"]),
                ModelEquation("5.19", r"r_{bL} = 1/p_{bL}", "Bond yield (perpetuity)", ["r_bL","p_bL"]),
                ModelEquation("5.22", r"YD^e_r = YD_{r-1}", "Adaptive expectations", ["YDr_e"]),
            ],
            output_variables={'output': 'Y', 'inflation': None, 'interest_rate': 'r_bL'},
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'portfolio_choice', 'govt_budget', 'central_bank', 'forward_expectations'],
        )

    def __init__(
        self,
        alpha1: float = 0.8,
        alpha2: float = 0.2,
        theta: float = 0.20,
        # Lambda matrix (3x3 rate-of-return + intercepts + income coefficients)
        # Intercepts (shares at zero rates, normal income)
        lambda10: float = 0.40,
        lambda20: float = 0.25,
        lambda30: float = 0.35,
        # Rate-of-return cross-effects (symmetric off-diagonal)
        lambda12: float = -0.3,
        lambda13: float = -0.2,
        lambda23: float = -0.1,
        # Income coefficients
        lambda14: float = 0.20,
        lambda24: float = -0.10,
        lambda34: float = -0.10,
        # Expected capital gain weight
        chi: float = 0.1,
        G: float = 20.0,
        r_b: float = 0.025,
        p_bL_bar: float = 20.0,
    ):
        super().__init__(
            name="LP",
            description="Liquidity Preference with 3-asset Tobin portfolio (GL Ch. 5)"
        )

        self.G_value = G
        self.r_b_value = r_b
        self.p_bL_bar = p_bL_bar

        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('theta', theta)
        self.set_parameter('chi', chi)

        # Build lambda matrix with adding-up constraints
        # Diagonal from horizontal constraints: lambda_ii = -(lambda_ij + lambda_ik)
        lambda11 = -(lambda12 + lambda13)  # = 0.5
        lambda22 = -(lambda12 + lambda23)  # = 0.4 (note: lambda21 = lambda12 by symmetry)
        lambda33 = -(lambda13 + lambda23)  # = 0.3

        self._lambda_intercept = np.array([lambda10, lambda20, lambda30])
        self._lambda_rate = np.array([
            [lambda11, lambda12, lambda13],
            [lambda12, lambda22, lambda23],
            [lambda13, lambda23, lambda33],
        ])
        self._lambda_income = np.array([lambda14, lambda24, lambda34])

        self.set_parameter('lambda10', lambda10)
        self.set_parameter('lambda20', lambda20)
        self.set_parameter('lambda30', lambda30)

        self._add_variables()
        self._add_equations()

    def _add_variables(self):
        self.add_variable('Y', 'GDP', 'endogenous', self.G_value / 0.4, 'billion $')
        self.add_variable('YDr', 'Regular disposable income', 'endogenous', 0.0)
        self.add_variable('YDr_e', 'Expected disposable income', 'endogenous', 0.0)
        self.add_variable('C', 'Consumption', 'endogenous', self.G_value * 0.8)
        self.add_variable('V', 'Household wealth', 'endogenous', 80.0)
        self.add_variable('Ve', 'Expected wealth', 'endogenous', 80.0)
        self.add_variable('CG', 'Capital gains', 'endogenous', 0.0)
        self.add_variable('T', 'Taxes', 'endogenous', 0.0)
        self.add_variable('H_h', 'Money held', 'endogenous', 30.0)
        self.add_variable('H_d', 'Money demanded', 'endogenous', 30.0)
        self.add_variable('H_s', 'Money supply', 'endogenous', 30.0)
        self.add_variable('B_h', 'Bills held', 'endogenous', 20.0)
        self.add_variable('B_d', 'Bills demanded', 'endogenous', 20.0)
        self.add_variable('B_s', 'Bill supply', 'endogenous', 40.0)
        self.add_variable('B_cb', 'CB bill holdings', 'endogenous', 20.0)
        self.add_variable('BL_h', 'Bonds held (quantity)', 'endogenous', 1.5)
        self.add_variable('BL_d', 'Bonds demanded (quantity)', 'endogenous', 1.5)
        self.add_variable('BL_s', 'Bond supply', 'endogenous', 1.5)
        self.add_variable('p_bL', 'Bond price', 'endogenous', 20.0)
        self.add_variable('r_bL', 'Long rate', 'endogenous', 0.05)
        self.add_variable('ERr_bL', 'Expected return on bonds', 'endogenous', 0.05)
        self.add_variable('p_bL_e', 'Expected bond price', 'endogenous', 20.0)
        self.add_variable('G', 'Government spending', 'exogenous', self.G_value)
        self.add_variable('r_b', 'Bill rate', 'exogenous', self.r_b_value)

    def _add_equations(self):
        # 5.1: Y = C + G
        def eq_Y(t, v, p, x):
            return v.loc[t, 'C'] + self.G_value
        self.add_equation('Y', eq_Y)

        # 5.3: T = theta * (Y + r_b * B_h(-1) + BL_h(-1))
        def eq_T(t, v, p, x):
            Y = v.loc[t, 'Y']
            if t > 0:
                return p['theta'] * (Y + self.r_b_value * v.loc[t-1, 'B_h'] + v.loc[t-1, 'BL_h'])
            return p['theta'] * Y
        self.add_equation('T', eq_T)

        # 5.2: YDr = Y - T + r_b * B_h(-1) + BL_h(-1)
        def eq_YDr(t, v, p, x):
            Y = v.loc[t, 'Y']
            T = v.loc[t, 'T']
            if t > 0:
                return Y - T + self.r_b_value * v.loc[t-1, 'B_h'] + v.loc[t-1, 'BL_h']
            return Y - T
        self.add_equation('YDr', eq_YDr)

        # 5.22: YDr_e = YDr(-1)
        def eq_YDr_e(t, v, p, x):
            if t > 0:
                return v.loc[t-1, 'YDr']
            return v.loc[t, 'YDr']
        self.add_equation('YDr_e', eq_YDr_e)

        # 5.6: C = alpha1 * YDr_e + alpha2 * V(-1)
        def eq_C(t, v, p, x):
            YDr_e = v.loc[t, 'YDr_e']
            V_lag = v.loc[t-1, 'V'] if t > 0 else v.loc[0, 'V']
            return p['alpha1'] * YDr_e + p['alpha2'] * V_lag
        self.add_equation('C', eq_C)

        # 5.5: CG = dp_bL * BL_h(-1)
        def eq_CG(t, v, p, x):
            if t > 0:
                return (v.loc[t, 'p_bL'] - v.loc[t-1, 'p_bL']) * v.loc[t-1, 'BL_h']
            return 0.0
        self.add_equation('CG', eq_CG)

        # 5.4: V = V(-1) + (YDr - C) + CG
        def eq_V(t, v, p, x):
            if t > 0:
                return v.loc[t-1, 'V'] + (v.loc[t, 'YDr'] - v.loc[t, 'C']) + v.loc[t, 'CG']
            return 80.0
        self.add_equation('V', eq_V)

        # 5.7: Ve = V(-1) + (YDr_e - C) + CG
        def eq_Ve(t, v, p, x):
            if t > 0:
                return v.loc[t-1, 'V'] + (v.loc[t, 'YDr_e'] - v.loc[t, 'C']) + v.loc[t, 'CG']
            return v.loc[t, 'V']
        self.add_equation('Ve', eq_Ve)

        # 5.24: p_bL = p_bL_bar (exogenous)
        def eq_p_bL(t, v, p, x):
            return self.p_bL_bar
        self.add_equation('p_bL', eq_p_bL)

        # 5.19: r_bL = 1 / p_bL
        def eq_r_bL(t, v, p, x):
            p_bL = v.loc[t, 'p_bL']
            return 1.0 / max(p_bL, 0.01)
        self.add_equation('r_bL', eq_r_bL)

        # 5.20: p_bL_e = p_bL (static expectations baseline)
        def eq_p_bL_e(t, v, p, x):
            return v.loc[t, 'p_bL']
        self.add_equation('p_bL_e', eq_p_bL_e)

        # 5.18: ERr_bL = r_bL + chi * (p_bL_e - p_bL) / p_bL
        def eq_ERr_bL(t, v, p, x):
            r_bL = v.loc[t, 'r_bL']
            p_bL = v.loc[t, 'p_bL']
            p_bL_e = v.loc[t, 'p_bL_e']
            chi = p['chi']
            if p_bL > 0.01:
                return r_bL + chi * (p_bL_e - p_bL) / p_bL
            return r_bL
        self.add_equation('ERr_bL', eq_ERr_bL)

        # 5.10: B_d from Tobin portfolio (row 2 of lambda matrix)
        def eq_B_d(t, v, p, x):
            Ve = v.loc[t, 'Ve']
            r_b = self.r_b_value
            ERr = v.loc[t, 'ERr_bL']
            YDr_e = v.loc[t, 'YDr_e']
            rates = np.array([0.0, r_b, ERr])
            share = self._lambda_intercept[1] + self._lambda_rate[1] @ rates + self._lambda_income[1] * (YDr_e / max(Ve, 1))
            share = max(0.0, min(1.0, share))
            return Ve * share
        self.add_equation('B_d', eq_B_d)

        # 5.11: BL_d from Tobin portfolio (row 3 of lambda matrix)
        def eq_BL_d(t, v, p, x):
            Ve = v.loc[t, 'Ve']
            r_b = self.r_b_value
            ERr = v.loc[t, 'ERr_bL']
            YDr_e = v.loc[t, 'YDr_e']
            p_bL = v.loc[t, 'p_bL']
            rates = np.array([0.0, r_b, ERr])
            share = self._lambda_intercept[2] + self._lambda_rate[2] @ rates + self._lambda_income[2] * (YDr_e / max(Ve, 1))
            share = max(0.0, min(1.0, share))
            bond_value = Ve * share
            return bond_value / max(p_bL, 0.01)
        self.add_equation('BL_d', eq_BL_d)

        # 5.12: B_h = B_d
        def eq_B_h(t, v, p, x):
            return v.loc[t, 'B_d']
        self.add_equation('B_h', eq_B_h)

        # 5.13: BL_h = BL_d
        def eq_BL_h(t, v, p, x):
            return v.loc[t, 'BL_d']
        self.add_equation('BL_h', eq_BL_h)

        # 5.9: H_d = Ve - B_d - p_bL * BL_d
        def eq_H_d(t, v, p, x):
            Ve = v.loc[t, 'Ve']
            B_d = v.loc[t, 'B_d']
            p_bL = v.loc[t, 'p_bL']
            BL_d = v.loc[t, 'BL_d']
            return max(Ve - B_d - p_bL * BL_d, 0.0)
        self.add_equation('H_d', eq_H_d)

        # 5.8: H_h = V - B_h - p_bL * BL_h
        def eq_H_h(t, v, p, x):
            V = v.loc[t, 'V']
            B_h = v.loc[t, 'B_h']
            p_bL = v.loc[t, 'p_bL']
            BL_h = v.loc[t, 'BL_h']
            return max(V - B_h - p_bL * BL_h, 0.0)
        self.add_equation('H_h', eq_H_h)

        # 5.17: BL_s = BL_h
        def eq_BL_s(t, v, p, x):
            return v.loc[t, 'BL_h']
        self.add_equation('BL_s', eq_BL_s)

        # 5.14: dBs = (G + r_b*Bs(-1) + BLs(-1)) - (T + r_b*Bcb(-1)) - dBLs*p_bL
        def eq_B_s(t, v, p, x):
            if t > 0:
                Bs_lag = v.loc[t-1, 'B_s']
                BLs_lag = v.loc[t-1, 'BL_s']
                Bcb_lag = v.loc[t-1, 'B_cb']
                T = v.loc[t, 'T']
                p_bL = v.loc[t, 'p_bL']
                BL_s = v.loc[t, 'BL_s']
                dBL_s = BL_s - BLs_lag
                return Bs_lag + (self.G_value + self.r_b_value * Bs_lag + BLs_lag) - (T + self.r_b_value * Bcb_lag) - dBL_s * p_bL
            return 40.0
        self.add_equation('B_s', eq_B_s)

        # 5.16: B_cb = B_s - B_h
        def eq_B_cb(t, v, p, x):
            return v.loc[t, 'B_s'] - v.loc[t, 'B_h']
        self.add_equation('B_cb', eq_B_cb)

        # 5.15: dHs = dBcb
        def eq_H_s(t, v, p, x):
            if t > 0:
                Hs_lag = v.loc[t-1, 'H_s']
                Bcb = v.loc[t, 'B_cb']
                Bcb_lag = v.loc[t-1, 'B_cb']
                return Hs_lag + (Bcb - Bcb_lag)
            return 30.0
        self.add_equation('H_s', eq_H_s)

    def simulate(self, periods: int = 100, solver: Optional[GaussSeidelSolver] = None) -> pd.DataFrame:
        if solver is None:
            solver = GaussSeidelSolver(max_iterations=1000, tolerance=1e-6)
        self.results = simulate_model(self, periods, solver)
        return self.results

    def check_consistency(self, period: int = -1) -> Dict[str, float]:
        if self.results is None:
            raise ValueError("No results. Run simulate() first.")
        r = self.results.iloc[period]
        residuals = {}
        residuals['GDP identity'] = r['Y'] - r['C'] - self.G_value
        residuals['Wealth identity'] = r['V'] - r['H_h'] - r['B_h'] - r['p_bL'] * r['BL_h']
        residuals['Money mkt'] = r['H_h'] - r['H_s']
        return residuals
