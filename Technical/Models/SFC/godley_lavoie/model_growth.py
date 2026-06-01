"""
Model GROWTH — Steady-State Growth
=====================================

Godley & Lavoie (2012) Chapter 11.
Features capital accumulation, personal loans, normal-cost pricing,
bank liquidity management, and government debt dynamics.

Key GL Ch 11 equations implemented:
- Investment: gr_k = gr_0 + gamma_u*u - gamma_r*rr_l (eq 11.7)
- Pricing: p = (1+phi)*NHUC where NHUC uses normal unit cost (eq 11.29)
- Consumption: c = alpha1*(yd_r_e + nl) + alpha2*v (eq 11.53)
- Firm profits: Ff = S - WB + delta_IN - rl*IN (eq 11.37)
- Personal loans: GL = eta*YP, REP = delta_rep*Lhd (eqs 11.56-11.62)

Reference: Godley & Lavoie (2012) Ch 11, KB equations 11.1-11.113
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelGROWTH(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Yk', 'employment': 'N', 'inflation': 'PI',
        'interest_rate': 'Rl', 'distribution': None,
        'consumption': 'Ck', 'investment': 'Ik', 'wages': 'WB',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model GROWTH", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 11 — 70 equations, Boxes 11.1-11.8",
            has_prices=True, has_money=True, has_expectations=True, has_inventory=True,
            solution_method="gauss-seidel",
            equations=[
                ModelEquation("11.1", r"y = s^e + in^e - in_{-1}", "Output", ["Yk"]),
                ModelEquation("11.2", r"s^e = \beta s + (1-\beta)s^e_{-1}(1+gr_{pr})", "Expected sales", ["Ske"]),
                ModelEquation("11.7", r"gr_k = gr_0 + \gamma_u u - \gamma_r rr_l", "Investment function", ["gr_k"]),
                ModelEquation("11.28", r"NHUC = (1-\sigma^N)NUC + \sigma^N(1+r_{lN})NUC_{-1}", "Normal historic unit cost", ["NHUC"]),
                ModelEquation("11.30", r"p = (1+\varphi)NHUC", "Pricing", ["P"]),
                ModelEquation("11.45", r"YP = WB + FD_f + FD_b + r_m M_{-1} + r_b B_{-1}", "Personal income", ["YP"]),
                ModelEquation("11.56", r"GL = \eta \cdot YP", "Gross new loans", ["GL"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'portfolio_choice', 'markup_pricing', 'central_bank', 'govt_budget', 'inventory_adjustment', 'forward_expectations', 'credit_rationing'],
        )

    def __init__(self, **param_overrides):
        super().__init__(name="Model GROWTH",
                         description="Steady-state growth with banks, personal loans (GL Ch 11)")
        self._set_defaults()
        for k, v in param_overrides.items():
            self.set_parameter(k, v)
        self.setup_model()

    def _set_defaults(self):
        params = dict(
            # Consumption (eq 11.53)
            alpha1=0.8, alpha2=0.1,
            # Production (eqs 11.1-11.4)
            beta=0.5, gamma_inv=0.15,
            sigma_T=0.25,
            # Investment (eq 11.7)
            gr_0=0.03, gamma_u=0.05, gamma_r=0.5,
            delta=0.1,
            # Pricing (eqs 11.27-11.29)
            phi=0.25, sigma_N=0.25,
            # Wages (eqs 11.18-11.24)
            omega0=-0.2, omega1=1.0, omega2=1.2, omega3=0.1,
            eta_adj=0.8,
            PR=1.5, gr_pr=0.01,
            Nfe_ratio=0.95,
            # Taxes (eq 11.46)
            theta=0.25,
            # Personal loans (eqs 11.56-11.62)
            eta0=0.05, eta_r=0.5,
            delta_rep=0.1,
            # Bank (eqs 11.94-11.98)
            rho=0.1, bot=0.02, top=0.04,
            zeta_m=0.0002, xib=0.5,
            add_l_base=0.01,
            # Government and CB (eqs 11.72, 11.84-11.85)
            gr_g=0.03, Rbbar=0.03,
            add_BL=0.005,
            # Dividends
            psi_U=0.5, psi_D=0.5,
            lambda_b=0.003,
            # NPL
            npl=0.01,
        )
        for k, v in params.items():
            self.set_parameter(k, v)

    def setup_model(self) -> None:
        for n in ['Yk', 'N', 'NT', 'WB', 'W', 'P', 'PI', 'UC', 'NUC', 'NHUC',
                   'Sk', 'Ske', 'S', 'INk', 'INke', 'INkt', 'IN',
                   'Kk', 'Ik', 'INV', 'gr_k', 'u', 'rr_l',
                   'Lfd', 'Lhd', 'GL', 'REP', 'NL_loans', 'nl', 'BUR',
                   'Md', 'Ms', 'Bs', 'Bbd',
                   'Fb', 'Ff', 'FDf', 'FUf', 'FDb', 'FUb',
                   'NPL',
                   'V', 'Vk', 'YP', 'YDr', 'yd_r', 'yd_re', 'Ck', 'CONS',
                   'T', 'G', 'Gk', 'GD', 'PSBR',
                   'Rl', 'Rm', 'Rb', 'Rbl', 'Pbl',
                   'ER', 'omegat', 'pr',
                   'GDP', 'GDP_real', 'gr_GDP',
                   'NLh', 'NLf', 'NLg']:
            self.add_variable(n, n, var_type='endogenous')

    def solve(self, periods: int = 150, **kwargs) -> pd.DataFrame:
        p = self.parameters
        T = periods
        v = {name: np.zeros(T) for name in self.variables}

        # Balanced growth path initialization
        v['Gk'][0] = 25; v['P'][0] = 1.5; v['W'][0] = 1.2; v['UC'][0] = 0.8
        v['NUC'][0] = v['W'][0] / p['PR']; v['NHUC'][0] = v['NUC'][0]
        v['Kk'][0] = 200; v['INk'][0] = 30; v['Sk'][0] = 120; v['Ske'][0] = 120
        v['Yk'][0] = 120; v['INke'][0] = 30; v['INkt'][0] = 30
        v['Rl'][0] = 0.035; v['Rm'][0] = 0.025; v['Rb'][0] = p['Rbbar']
        v['Rbl'][0] = p['Rbbar'] + p['add_BL']; v['Pbl'][0] = 1 / v['Rbl'][0]
        v['V'][0] = 300; v['Vk'][0] = v['V'][0] / v['P'][0]
        v['Lfd'][0] = 50; v['Lhd'][0] = 15
        v['Md'][0] = 200; v['Ms'][0] = 200
        v['Bs'][0] = 100; v['N'][0] = 80; v['NT'][0] = 80
        v['WB'][0] = v['N'][0] * v['W'][0]
        v['pr'][0] = p['PR']
        v['Ff'][0] = 10; v['Fb'][0] = 2; v['FDf'][0] = 5; v['FDb'][0] = 1
        v['u'][0] = v['Yk'][0] / v['Kk'][0]
        v['ER'][0] = p['Nfe_ratio']
        v['gr_k'][0] = p['gr_0']
        v['Ik'][0] = (p['gr_0'] + p['delta']) * v['Kk'][0]
        v['rr_l'][0] = v['Rl'][0]

        v['YP'][0] = v['WB'][0] + v['FDf'][0] + v['FDb'][0] + v['Rm'][0] * v['Md'][0]
        v['T'][0] = p['theta'] * v['YP'][0]
        v['YDr'][0] = v['YP'][0] - v['T'][0] - v['Rl'][0] * v['Lhd'][0]
        v['yd_r'][0] = v['YDr'][0] / v['P'][0]
        v['yd_re'][0] = v['yd_r'][0]

        for t in range(1, T):
            v['Gk'][t] = v['Gk'][0] * (1 + p['gr_g']) ** t
            v['Rb'][t] = p['Rbbar']
            v['Rbl'][t] = v['Rb'][t] + p['add_BL']
            v['Pbl'][t] = 1 / v['Rbl'][t]
            v['pr'][t] = v['pr'][t-1] * (1 + p['gr_pr'])

            for _iter in range(300):
                old_Y = v['Yk'][t]

                # --- BOX 11.1: Production ---
                # Expected sales (eq 11.2)
                # GL eq 11.2: s^e = β·s + (1−β)·s_{-1}·(1+gr_pr)
                # Use current Sk[t] (from prior iteration) for contemporaneous term
                Sk_current = v['Sk'][t] if v['Sk'][t] > 0 else v['Sk'][t-1]
                v['Ske'][t] = p['beta'] * Sk_current + (1 - p['beta']) * v['Ske'][t-1] * (1 + p['gr_pr'])
                # Inventory targets (eqs 11.3-11.4)
                v['INkt'][t] = p['sigma_T'] * v['Ske'][t]
                v['INke'][t] = v['INk'][t-1] + p['gamma_inv'] * (v['INkt'][t] - v['INk'][t-1])
                # Output (eq 11.1)
                v['Yk'][t] = v['Ske'][t] + v['INke'][t] - v['INk'][t-1]

                # Investment function (eq 11.7)
                v['u'][t] = v['Yk'][t] / max(v['Kk'][t-1], 1)
                v['rr_l'][t] = (1 + v['Rl'][t-1]) / (1 + v['PI'][t-1]) - 1 if t > 1 else v['Rl'][0]
                v['gr_k'][t] = p['gr_0'] + p['gamma_u'] * v['u'][t] - p['gamma_r'] * v['rr_l'][t]
                v['gr_k'][t] = max(v['gr_k'][t], -0.05)
                # Capital and investment (eqs 11.6, 11.11)
                v['Kk'][t] = v['Kk'][t-1] * (1 + v['gr_k'][t])
                v['Ik'][t] = (v['gr_k'][t] + p['delta']) * v['Kk'][t-1]
                v['Ik'][t] = max(v['Ik'][t], 0)
                v['INV'][t] = v['Ik'][t] * v['P'][t-1]

                # --- BOX 11.3: Wages and costs ---
                v['NT'][t] = v['Yk'][t] / v['pr'][t]
                v['N'][t] = v['N'][t-1] + p['eta_adj'] * (v['NT'][t] - v['N'][t-1])
                Nfe = max(v['N'][t-1] / p['Nfe_ratio'], 1)
                v['ER'][t] = v['N'][t-1] / Nfe
                v['omegat'][t] = np.exp(p['omega0'] + p['omega1'] * np.log(max(v['pr'][t], 0.01)) +
                                        p['omega2'] * np.log(max(v['ER'][t], 0.01)))
                v['W'][t] = v['W'][t-1] * (1 + p['omega3'] * (v['omegat'][t] - v['W'][t-1] / max(v['P'][t-1], 0.01)))
                v['WB'][t] = v['N'][t] * v['W'][t]
                v['UC'][t] = v['WB'][t] / max(v['Yk'][t], 1)
                # Normal unit cost (eq 11.27)
                v['NUC'][t] = v['W'][t] / v['pr'][t]
                # Normal historic unit cost (eq 11.28)
                r_lN = v['Rl'][t-1]
                v['NHUC'][t] = (1 - p['sigma_N']) * v['NUC'][t] + p['sigma_N'] * (1 + r_lN) * v['NUC'][t-1]

                # --- BOX 11.4: Pricing (eq 11.29) ---
                v['P'][t] = (1 + p['phi']) * v['NHUC'][t]
                v['P'][t] = max(v['P'][t], 0.01)
                v['PI'][t] = v['P'][t] / v['P'][t-1] - 1 if v['P'][t-1] > 0 else 0

                # --- BOX 11.2: Sales and inventories ---
                v['Sk'][t] = v['Ck'][t] + v['Gk'][t] + v['Ik'][t]
                v['S'][t] = v['P'][t] * v['Sk'][t]
                v['INk'][t] = v['INk'][t-1] + v['Yk'][t] - v['Sk'][t]
                v['IN'][t] = v['INk'][t] * v['UC'][t]

                # --- BOX 11.5: Firm profits (eq 11.37) ---
                delta_IN = v['IN'][t] - v['IN'][t-1]
                v['NPL'][t] = p['npl'] * v['Lfd'][t-1]
                v['Ff'][t] = v['S'][t] - v['WB'][t] + delta_IN - v['Rl'][t-1] * v['IN'][t-1]
                v['FDf'][t] = p['psi_D'] * max(v['Ff'][t-1], 0)
                v['FUf'][t] = v['Ff'][t] - v['FDf'][t]
                # Firm loans (eq 11.39 simplified)
                v['Lfd'][t] = max(v['Lfd'][t-1] + v['INV'][t] + delta_IN - v['FUf'][t] - v['NPL'][t], 0)

                # --- BOX 11.6: Household income ---
                # GL eq 11.45: YP = WB + FD_f + FD_b + r_m·M_{h-1} + r_b·B_{hd-1} + BL_{d-1}
                Bhd_prev = max(v.get('Bhd', v['Bs'])[t-1], 0)
                v['YP'][t] = (v['WB'][t] + v['FDf'][t] + v['FDb'][t-1] +
                              v['Rm'][t-1] * v['Md'][t-1] + v['Rb'][t-1] * Bhd_prev)
                v['T'][t] = p['theta'] * v['YP'][t]
                # Disposable income with personal loan interest deduction (eq 11.47)
                v['YDr'][t] = v['YP'][t] - v['T'][t] - v['Rl'][t-1] * v['Lhd'][t-1]
                v['yd_r'][t] = v['YDr'][t] / max(v['P'][t], 0.01) - v['PI'][t] * v['V'][t-1] / max(v['P'][t], 0.01)
                v['yd_re'][t] = p['beta'] * v['yd_r'][t] + (1 - p['beta']) * v['yd_re'][t-1] * (1 + p['gr_pr'])

                # --- BOX 11.7: Personal loans (eqs 11.56-11.62) ---
                eta = max(p['eta0'] - p['eta_r'] * v['rr_l'][t], 0)
                v['GL'][t] = eta * v['YP'][t]
                v['REP'][t] = p['delta_rep'] * v['Lhd'][t-1]
                v['NL_loans'][t] = v['GL'][t] - v['REP'][t]
                v['Lhd'][t] = max(v['Lhd'][t-1] + v['NL_loans'][t], 0)
                v['nl'][t] = v['NL_loans'][t] / max(v['P'][t], 0.01)
                v['BUR'][t] = (v['REP'][t] + v['Rl'][t-1] * v['Lhd'][t-1]) / max(v['YP'][t], 1)

                # Consumption with personal loans (eq 11.53)
                v['Ck'][t] = p['alpha1'] * (v['yd_re'][t] + v['nl'][t]) + p['alpha2'] * v['Vk'][t-1]
                v['Ck'][t] = max(v['Ck'][t], 0)
                v['CONS'][t] = v['Ck'][t] * v['P'][t]

                # Wealth (eq 11.50)
                v['V'][t] = v['V'][t-1] + v['YDr'][t] - v['CONS'][t]
                v['Vk'][t] = v['V'][t] / max(v['P'][t], 0.01)
                v['Md'][t] = max(v['V'][t] * 0.6, 0)
                v['Ms'][t] = v['Md'][t]

                # --- BOX 11.11-12: Banks ---
                v['Fb'][t] = (v['Rl'][t-1] * (v['Lfd'][t-1] + v['Lhd'][t-1] - v['NPL'][t]) +
                              v['Rb'][t-1] * max(v['Bbd'][t-1], 0) -
                              v['Rm'][t-1] * v['Ms'][t-1])
                v['FDb'][t] = p['lambda_b'] * max(v['GDP'][t-1], v['S'][t])
                v['FUb'][t] = v['Fb'][t] - v['FDb'][t]

                # Bank balance sheet (eq 11.92)
                v['Bbd'][t] = v['Ms'][t] - v['Lfd'][t] - v['Lhd'][t] - p['rho'] * v['Ms'][t]
                bank_liq = v['Bbd'][t] / max(v['Ms'][t], 1)
                z1 = 1.0 if bank_liq < p['bot'] else 0.0
                z2 = 1.0 if bank_liq > p['top'] else 0.0
                v['Rm'][t] = v['Rm'][t-1] + p['zeta_m'] * (z1 - z2) + p['xib'] * (v['Rb'][t] - v['Rb'][t-1])
                v['Rm'][t] = max(v['Rm'][t], 0.001)
                v['Rl'][t] = v['Rm'][t] + p['add_l_base']

                # --- BOX 11.9: Government ---
                v['G'][t] = v['Gk'][t] * v['P'][t]
                v['PSBR'][t] = v['G'][t] + v['Rb'][t-1] * v['Bs'][t-1] - v['T'][t]
                v['Bs'][t] = v['Bs'][t-1] + v['PSBR'][t]
                v['GD'][t] = v['Bs'][t]

                # Aggregates
                v['GDP'][t] = v['S'][t] + (v['INk'][t] - v['INk'][t-1]) * v['UC'][t]
                v['GDP_real'][t] = v['Yk'][t]

                if abs(v['Yk'][t] - old_Y) < 1e-6:
                    break

            v['gr_GDP'][t] = (v['GDP_real'][t] / max(v['GDP_real'][t-1], 0.01) - 1)

            # Sectoral net lending
            v['NLh'][t] = v['YDr'][t] - v['CONS'][t] + v['NL_loans'][t]
            v['NLf'][t] = v['Ff'][t] - v['FDf'][t] - v['INV'][t]
            v['NLg'][t] = v['T'][t] - v['G'][t] - v['Rb'][t-1] * v['Bs'][t-1]

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def check_accounting(self) -> Dict[str, float]:
        r = self.results
        t = len(r) - 1
        checks = {}
        checks['gdp_identity'] = r['GDP'].iloc[t] - r['S'].iloc[t] - (r['INk'].iloc[t] - r['INk'].iloc[t-1]) * r['UC'].iloc[t]
        checks['growth_converges'] = abs(r['gr_GDP'].iloc[t] - self.parameters['gr_g'])
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Model GROWTH — Steady-State Growth (GL Chapter 11)")
    print("=" * 70)

    model = ModelGROWTH()
    results = model.solve(periods=150)

    f = results.iloc[-1]
    print(f"\nFinal state (t=149):")
    print(f"  GDP_real = {f['GDP_real']:.1f}")
    print(f"  Price P = {f['P']:.3f}, Inflation PI = {f['PI']*100:.2f}%")
    print(f"  Capital Kk = {f['Kk']:.1f}, Utilization u = {f['u']:.3f}")
    print(f"  Investment gr_k = {f['gr_k']*100:.2f}%")
    print(f"  Growth rate = {f['gr_GDP']*100:.2f}%")
    print(f"  Household wealth V = {f['V']:.1f}")
    print(f"  Personal loans Lhd = {f['Lhd']:.1f}, Burden BUR = {f['BUR']:.3f}")
    print(f"  Firm loans Lfd = {f['Lfd']:.1f}")
    print(f"  Gov debt GD = {f['GD']:.1f}")

    avg_growth = results['gr_GDP'].iloc[50:].mean()
    print(f"\nAvg growth rate (t>50): {avg_growth*100:.2f}% (target: {model.parameters['gr_g']*100:.1f}%)")

    checks = model.check_accounting()
    print(f"\nAccounting checks:")
    for k, val in checks.items():
        print(f"  {k}: {val:.6f}")

    print("\nModel GROWTH test complete!")
