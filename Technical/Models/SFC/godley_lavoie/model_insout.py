"""
Model INSOUT — Full Inside-Outside Money
==========================================

Godley & Lavoie (2012) Chapter 10.
The most complex GL model. Features:
- Inside money (bank deposits) AND outside money (government cash)
- Portfolio choice: cash, checking deposits, term deposits, bills, bonds
- Firms: inventories, pricing with markup, expected sales
- Banks: reserve requirements, liquidity management, endogenous interest rates
- Government: bills, bonds, fiscal policy
- Central bank: advances to banks, bill purchases
- Inflation: competing claims (workers target real wage, firms target markup)

80+ variables, conditional bank behavior (z1-z7 switches).

Reference: kennt/monetary-economics Chapter 10 Model INSOUT.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelINSOUT(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Yk', 'employment': 'N', 'inflation': 'PI',
        'interest_rate': 'Rl', 'distribution': None,
        'consumption': 'Ck', 'investment': None, 'wages': 'WB',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model INSOUT", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 10 — 83 equations, 5 sectors",
            has_prices=True, has_money=True, has_expectations=True, has_inventory=True,
            solution_method="gauss-seidel",
            equations=[
                ModelEquation("10.1", r"y = s^e + \gamma(in^T - in^e)", "Output", ["Yk"]),
                ModelEquation("10.5", r"p = (1+\varphi)NHUC", "Cost-plus pricing", ["P"]),
                ModelEquation("10.18", r"F_f = S - T - WB + \Delta IN - r_l IN_{-1}", "Firm profits", ["Ff"]),
                ModelEquation("10.20", r"YD_r = F + WB + r_m M2_{-1} + r_b B_{-1} + BL_{-1}", "Household income", ["YDr"]),
                ModelEquation("10.26", r"c = \alpha_0 + \alpha_1 yd^e_{kr} + \alpha_2 v_{k-1}", "Real consumption", ["Ck"]),
                ModelEquation("10.36-39", r"[H_d, M2_d, B_d, BL_d] = \Lambda V^e + ...", "4-asset Tobin portfolio", ["M2d","Bhd","BLd"]),
                ModelEquation("10.50", r"F_b = r_l L_{-1} + r_b B^b_{-1} - r_m M2^s_{-1} - r_a A_{-1}", "Bank profits", ["Fb"]),
                ModelEquation("10.56", r"\Delta B_s = PSBR - \Delta BL_s p_{bL}", "Govt budget", ["Bs"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'portfolio_choice', 'markup_pricing', 'central_bank', 'govt_budget', 'inventory_adjustment', 'forward_expectations'],
        )

    def __init__(self, **param_overrides):
        super().__init__(name="Model INSOUT",
                         description="Full inside-outside money (GL Ch 10)")
        self._set_defaults()
        for k, v in param_overrides.items():
            self.set_parameter(k, v)
        self.setup_model()

    def _set_defaults(self):
        params = dict(
            alpha0=0, alpha1=0.95, alpha2=0.05, beta=0.5,
            bot=0.02, botpm=0.002, eps=0.5, gamma=0.5,
            lambda20=0.52245, lambda21=20, lambda22=40, lambda23=-20,
            lambda24=-20, lambda25=-0.06,
            lambda30=0.47311, lambda31=40, lambda32=-20, lambda33=40,
            lambda34=-20, lambda35=-0.06,
            lambda40=0.17515, lambda41=20, lambda42=-20, lambda43=-20,
            lambda44=40, lambda45=-0.06,
            lambdac=0.1, phi=0.1, ro1=0.1, ro2=0.1,
            sigma0=0.3612, sigma1=3, tau=0.25,
            top=0.04, toppm=0.005,
            xib=0.9, xil=0.002, xim=0.0002,
            omega0=-0.32549, omega1=1, omega2=1.5, omega3=0.1,
            Gk=25, Nfe=133.28, PR=1,
            Rbbar=0.023, Rblbar=0.027, ERrbl=0.027,
        )
        for k, v in params.items():
            self.set_parameter(k, v)

    def setup_model(self) -> None:
        var_names = [
            'Yk', 'N', 'WB', 'UC', 'NHUC', 'P', 'PI', 'Sk', 'Ske', 'S',
            'INk', 'INke', 'INkt', 'IN', 'sigmat', 'sigmas',
            'Ld', 'Ls', 'Ff', 'Ffe', 'Fb', 'F', 'Fcb',
            'Ck', 'CONS', 'YDr', 'YDkr', 'YDkre', 'YDre', 'CG',
            'V', 'Ve', 'Vk', 'Vnc', 'Vnce',
            'Hhd', 'Hhh', 'M1d', 'M1h', 'M2h', 'M2d', 'Bhd', 'Bhh', 'BLd', 'BLh',
            'T', 'G', 'PSBR', 'Bs', 'BLs', 'Pbl', 'Rbl',
            'Hs', 'Hbs', 'Bcb', 'Rb', 'Ra', 'As', 'Ad',
            'M1s', 'M2s', 'Hbd', 'Bbd', 'Bbdn', 'BLR', 'BLRn',
            'Rm', 'Rl', 'BPM', 'W', 'omegat',
            'RRl', 'RRm', 'RRb', 'RRbl', 'Y',
        ]
        for name in var_names:
            self.add_variable(name, name, var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        T = periods

        # Initialize arrays for all 75+ variables
        v = {}
        for name in self.variables:
            v[name] = np.zeros(T)

        # Initial values (from notebook steady state)
        v['P'][0] = 1.38469; v['W'][0] = 1.0; v['UC'][0] = 1.0; v['NHUC'][0] = 1.0
        v['Sk'][0] = 133.277; v['Ske'][0] = 133.277; v['Yk'][0] = 133.277
        v['INk'][0] = 38.07; v['INke'][0] = 38.07; v['IN'][0] = 38.0676
        v['Ld'][0] = 38.0676; v['Ls'][0] = 38.0676
        v['Vk'][0] = 108.285; v['V'][0] = 108.285 * 1.38469
        v['Ve'][0] = v['V'][0]; v['Vnc'][0] = v['V'][0] - 14.992
        v['Vnce'][0] = v['Vnc'][0]
        v['M2d'][0] = 39.667; v['M2h'][0] = 39.667; v['M2s'][0] = 39.667
        v['Bhd'][0] = 49.69136; v['Bhh'][0] = 49.69136
        v['BLh'][0] = 1.12309; v['BLd'][0] = 1.12309; v['BLs'][0] = 1.12309
        v['Bs'][0] = 70.25162; v['Bcb'][0] = 19.355
        v['Bbd'][0] = 1.19481; v['Bbdn'][0] = 1.19481
        v['M1h'][0] = 3.9482; v['M1s'][0] = 3.9482
        v['Hhd'][0] = 14.992; v['Hhh'][0] = 14.992; v['Hs'][0] = 14.992 + 4.36249
        v['Hbd'][0] = 4.36249; v['Hbs'][0] = 4.36249
        v['Rb'][0] = 0.023; v['Ra'][0] = 0.023; v['Rl'][0] = 0.02515
        v['Rm'][0] = 0.02095; v['Rbl'][0] = 0.027
        v['Pbl'][0] = 1 / 0.027; v['BLRn'][0] = 0.02737
        v['Fb'][0] = 0.1535; v['BPM'][0] = 0.003
        v['YDkr'][0] = 108.28; v['YDkre'][0] = 108.28
        v['omegat'][0] = 0.72215
        v['N'][0] = 133.28; v['WB'][0] = 133.28
        v['sigmat'][0] = p['sigma0'] - p['sigma1'] * v['Rl'][0]

        for t in range(1, T):
            # Exogenous
            v['Rb'][t] = p['Rbbar']
            v['Ra'][t] = v['Rb'][t]
            v['Rbl'][t] = p['Rblbar']
            v['Pbl'][t] = 1 / v['Rbl'][t]
            v['G'][t] = p['Gk'] * v['P'][t-1]

            for _iter in range(300):
                old_Yk = v['Yk'][t]

                # Box 10.1: Firms' decisions
                v['Ske'][t] = p['beta'] * v['Sk'][t-1] + (1 - p['beta']) * v['Ske'][t-1]
                v['sigmat'][t] = p['sigma0'] - p['sigma1'] * v['Rl'][t-1]
                v['INkt'][t] = v['sigmat'][t] * v['Ske'][t]
                v['INke'][t] = v['INk'][t-1] + p['gamma'] * (v['INkt'][t] - v['INk'][t-1])
                v['Yk'][t] = v['Ske'][t] + v['INke'][t] - v['INk'][t-1]
                v['N'][t] = v['Yk'][t] / p['PR']
                v['WB'][t] = v['N'][t] * v['W'][t-1]  # use lagged wage for this iteration
                v['UC'][t] = v['WB'][t] / v['Yk'][t] if v['Yk'][t] > 0 else v['UC'][t-1]
                v['NHUC'][t] = ((1 - v['sigmat'][t]) * v['UC'][t] +
                                v['sigmat'][t] * (1 + v['Rl'][t-1]) * v['UC'][t-1])
                v['P'][t] = (1 + p['tau']) * (1 + p['phi']) * v['NHUC'][t]
                v['PI'][t] = v['P'][t] / v['P'][t-1] - 1 if v['P'][t-1] > 0 else 0
                v['Ffe'][t] = (p['phi'] / (1 + p['phi'])) * (1 / (1 + p['tau'])) * v['P'][t] * v['Ske'][t]

                # Box 10.2: Firms realized
                v['Sk'][t] = v['Ck'][t] + p['Gk']
                v['S'][t] = v['P'][t] * v['Sk'][t]
                v['INk'][t] = v['INk'][t-1] + v['Yk'][t] - v['Sk'][t]
                v['IN'][t] = v['INk'][t] * v['UC'][t]
                v['Ld'][t] = v['IN'][t]
                v['Ls'][t] = v['Ld'][t]
                v['T'][t] = v['S'][t] * p['tau'] / (1 + p['tau'])
                v['Ff'][t] = (v['S'][t] - v['T'][t] - v['WB'][t] +
                              v['IN'][t] - v['IN'][t-1] - v['Rl'][t-1] * v['IN'][t-1])
                v['sigmas'][t] = v['INk'][t-1] / v['Sk'][t] if v['Sk'][t] > 0 else 0

                # Bank profits (moved before household income for correct timing)
                # GL eq 10.23: F = Ff + Fb (current period)
                Fb_current = (v['Rl'][t-1] * v['Ls'][t-1] + v['Rb'][t-1] * v['Bbd'][t-1] -
                              v['Rm'][t-1] * v['M2s'][t-1] - v['Ra'][t-1] * max(v['Ad'][t-1], 0))
                v['Fb'][t] = Fb_current

                # Box 10.3-4: Households
                v['YDr'][t] = (v['WB'][t] + v['Ff'][t] + v['Fb'][t] +
                               v['Rm'][t-1] * v['M2d'][t-1] + v['Rb'][t-1] * v['Bhh'][t-1] +
                               v['BLh'][t-1])
                v['F'][t] = v['Ff'][t] + v['Fb'][t]
                v['CG'][t] = (v['Pbl'][t] - v['Pbl'][t-1]) * v['BLh'][t-1]
                v['YDkr'][t] = (v['YDr'][t] - v['PI'][t] * v['V'][t-1]) / v['P'][t] if v['P'][t] > 0 else 0
                v['YDkre'][t] = p['eps'] * v['YDkr'][t-1] + (1 - p['eps']) * v['YDkre'][t-1]
                v['Ck'][t] = p['alpha0'] + p['alpha1'] * v['YDkre'][t] + p['alpha2'] * v['Vk'][t-1]
                v['CONS'][t] = v['Ck'][t] * v['P'][t]

                # Wealth
                v['V'][t] = v['V'][t-1] + v['YDr'][t] + v['CG'][t] - v['CONS'][t]
                v['Vk'][t] = v['V'][t] / v['P'][t] if v['P'][t] > 0 else 0
                v['Hhd'][t] = p['lambdac'] * v['CONS'][t]
                v['Vnc'][t] = v['V'][t] - v['Hhd'][t]
                v['YDre'][t] = v['P'][t] * v['YDkre'][t]
                v['Ve'][t] = v['V'][t-1] + v['YDre'][t] - v['CONS'][t]
                v['Vnce'][t] = v['Ve'][t] - v['Hhd'][t]

                # Portfolio (Box 10.5) — 4-asset Tobin: M1, M2, Bills, Bonds
                vnce_safe = max(v['Vnce'][t], 1.0)
                ydr_ratio = v['YDre'][t] / vnce_safe

                # M1 demand (GL eq 10.36) — lambda1x from vertical adding-up
                lam10 = 1.0 - p['lambda20'] - p['lambda30'] - p['lambda40']
                lam12 = 0.0 - p['lambda22'] - p['lambda32'] - p['lambda42']
                lam13 = 0.0 - p['lambda23'] - p['lambda33'] - p['lambda43']
                lam14 = 0.0 - p['lambda24'] - p['lambda34'] - p['lambda44']
                lam15 = 0.0 - p['lambda25'] - p['lambda35'] - p['lambda45']
                M1d_share = lam10 + lam12 * v['Rm'][t-1] + lam13 * v['Rb'][t] + lam14 * p['ERrbl'] + lam15 * ydr_ratio
                v['M1d'][t] = max(M1d_share * vnce_safe, 0)

                v['M2d'][t] = (p['lambda20'] + p['lambda22'] * v['Rm'][t-1] +
                               p['lambda23'] * v['Rb'][t] + p['lambda24'] * p['ERrbl'] +
                               p['lambda25'] * ydr_ratio) * vnce_safe
                v['Bhd'][t] = (p['lambda30'] + p['lambda32'] * v['Rm'][t-1] +
                               p['lambda33'] * v['Rb'][t] + p['lambda34'] * p['ERrbl'] +
                               p['lambda35'] * ydr_ratio) * vnce_safe
                v['BLd'][t] = ((p['lambda40'] + p['lambda42'] * v['Rm'][t-1] +
                                p['lambda43'] * v['Rb'][t] + p['lambda44'] * p['ERrbl'] +
                                p['lambda45'] * ydr_ratio) * vnce_safe / v['Pbl'][t]
                               if v['Pbl'][t] > 0 else 0)

                # Realized holdings (Box 10.7) — plans honored, M1 absorbs errors
                v['Hhh'][t] = v['Hhd'][t]
                v['Bhh'][t] = v['Bhd'][t]
                v['BLh'][t] = v['BLd'][t]
                v['BLs'][t] = v['BLd'][t]
                M1hn = v['Vnc'][t] - v['M2d'][t] - v['Bhd'][t] - v['Pbl'][t] * v['BLd'][t]
                z1 = 1.0 if M1hn >= 0 else 0.0
                z2 = 1.0 - z1
                v['M1h'][t] = M1hn * z1
                v['M2h'][t] = v['M2d'][t] * z1 + (v['Vnc'][t] - v['Bhh'][t] - v['Pbl'][t] * v['BLd'][t]) * z2

                # Government (Box 10.8)
                v['Fcb'][t] = v['Rb'][t-1] * v['Bcb'][t-1] + v['Ra'][t-1] * max(v['As'][t-1], 0)
                v['PSBR'][t] = (v['G'][t] + v['Rb'][t-1] * v['Bs'][t-1] + v['BLs'][t-1] -
                                v['T'][t] - v['Fcb'][t])
                v['Bs'][t] = v['Bs'][t-1] + v['PSBR'][t] - (v['BLs'][t] - v['BLs'][t-1]) * v['Pbl'][t]

                # Banks (Box 10.10-11)
                v['M1s'][t] = v['M1h'][t]
                v['M2s'][t] = v['M2h'][t]
                v['Hbd'][t] = p['ro1'] * v['M1s'][t] + p['ro2'] * v['M2s'][t]
                v['Bbdn'][t] = v['M1s'][t] + v['M2s'][t] - v['Ls'][t] - v['Hbd'][t]
                total_dep = v['M1s'][t] + v['M2s'][t]
                v['BLRn'][t] = v['Bbdn'][t] / total_dep if total_dep > 0 else 0
                z3 = 1.0 if v['BLRn'][t] < p['bot'] else 0.0
                v['Ad'][t] = (p['bot'] * total_dep - v['Bbdn'][t]) * z3
                v['As'][t] = v['Ad'][t]
                v['Bbd'][t] = v['Ad'][t] + v['M1s'][t] + v['M2s'][t] - v['Ls'][t] - v['Hbd'][t]
                v['BLR'][t] = v['Bbd'][t] / total_dep if total_dep > 0 else 0

                # Central bank (Box 10.9)
                v['Bcb'][t] = v['Bs'][t] - v['Bhh'][t] - v['Bbd'][t]
                v['Hs'][t] = v['Bcb'][t] + v['As'][t]
                v['Hbs'][t] = v['Hs'][t] - v['Hhd'][t]

                # Bank interest rates (Box 10.12)
                z4 = 1.0 if v['BLRn'][t-1] < p['bot'] else 0.0
                z4b = 1.0 if v['BLRn'][t-1] < (p['bot'] - 0.02) else 0.0
                z5 = 1.0 if v['BLRn'][t-1] > p['top'] else 0.0
                z5b = 1.0 if v['BLRn'][t-1] > (p['top'] + 0.02) else 0.0
                v['Rm'][t] = (v['Rm'][t-1] + 0.0001 * z4 + 0.0002 * z4b -
                              0.0001 * z5 - 0.0002 * z5b + p['xib'] * (v['Rb'][t] - v['Rb'][t-1]))

                # Fb already computed above (moved for correct GL timing)

                total_dep_lag = v['M1s'][t-1] + v['M2s'][t-1]
                total_dep_lag2 = v['M1s'][max(t-2, 0)] + v['M2s'][max(t-2, 0)]
                dep_sum = total_dep_lag + total_dep_lag2
                v['BPM'][t] = (v['Fb'][t] + v['Fb'][t-1]) / dep_sum if dep_sum > 0 else 0
                z6 = 1.0 if v['BPM'][t] < p['botpm'] else 0.0
                z7 = 1.0 if v['BPM'][t] > p['toppm'] else 0.0
                v['Rl'][t] = v['Rl'][t-1] + p['xil'] * (z6 - z7) + (v['Rb'][t] - v['Rb'][t-1])

                # Real rates
                v['RRl'][t] = (1 + v['Rl'][t]) / (1 + v['PI'][t]) - 1 if (1 + v['PI'][t]) > 0 else 0
                v['RRm'][t] = (1 + v['Rm'][t]) / (1 + v['PI'][t]) - 1 if (1 + v['PI'][t]) > 0 else 0
                v['RRb'][t] = (1 + v['Rb'][t]) / (1 + v['PI'][t]) - 1 if (1 + v['PI'][t]) > 0 else 0

                # Wages (inflation block)
                v['omegat'][t] = np.exp(p['omega0'] + p['omega1'] * np.log(max(p['PR'], 0.01)) +
                                       p['omega2'] * np.log(max(v['N'][t] / p['Nfe'], 0.01)))
                v['W'][t] = v['W'][t-1] * (1 + p['omega3'] * (v['omegat'][t-1] - v['W'][t-1] / v['P'][t-1]))

                v['Y'][t] = v['P'][t] * v['Sk'][t] + (v['INk'][t] - v['INk'][t-1]) * v['UC'][t]

                if abs(v['Yk'][t] - old_Yk) < 1e-6:
                    break

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def check_accounting(self) -> Dict[str, float]:
        r = self.results
        t = len(r) - 1
        checks = {}
        checks['bank_balance'] = (r['M1s'].iloc[t] + r['M2s'].iloc[t] -
                                  r['Ls'].iloc[t] - r['Bbd'].iloc[t] - r['Hbd'].iloc[t])
        checks['gov_budget'] = (r['T'].iloc[t] + r['Fcb'].iloc[t] -
                                r['G'].iloc[t] - r['Rb'].iloc[t-1] * r['Bs'].iloc[t-1] -
                                r['BLs'].iloc[t-1] + r['PSBR'].iloc[t])
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Model INSOUT — Full Inside-Outside Money (GL Chapter 10)")
    print("=" * 70)

    model = ModelINSOUT()
    results = model.solve(periods=80)

    f = results.iloc[-1]
    print(f"\nFinal state (t=79):")
    print(f"  Real output Yk = {f['Yk']:.1f}")
    print(f"  Price level P = {f['P']:.4f}")
    print(f"  Inflation PI = {f['PI']*100:.2f}%")
    print(f"  Wage W = {f['W']:.4f}")
    print(f"  Loan rate Rl = {f['Rl']*100:.2f}%")
    print(f"  Deposit rate Rm = {f['Rm']*100:.2f}%")
    print(f"  Bill rate Rb = {f['Rb']*100:.2f}%")
    print(f"  Household wealth V = {f['V']:.1f}")
    print(f"  Bank liquidity BLRn = {f['BLRn']:.4f}")

    checks = model.check_accounting()
    print(f"\nAccounting checks:")
    for k, v_val in checks.items():
        print(f"  {k}: {v_val:.4f}")

    print("\nModel INSOUT test complete!")
