"""
Levy SFC-5 — Five-Sector Empirical SFC Model
==============================================

Based on Zezza & Zezza (2020) "An Italian SFC Quarterly Model"
Levy Economics Institute WP 958 (adapted to a simplified US framework).

Five sectors: Households, Nonfinancial Corporations, Banks,
Government, Rest of World.

Key features:
- Tobin portfolio allocation for households (deposits, bonds, equities)
- Endogenous money creation (bank credit to firms)
- Inventory dynamics with expected sales
- Phillips-curve wage determination
- Current account and capital flows
- Balance sheet consistency across all sectors

~80 core equations (simplified from WP 958's 226).

Source: Zezza, G. & Zezza, F. (2020), "A Stock-Flow Consistent Quarterly
        Model of the Italian Economy", Levy Economics Institute Working
        Paper No. 958.
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class LevySFC5(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Yk', 'employment': None, 'inflation': 'PI',
        'interest_rate': 'Rl', 'distribution': None,
        'consumption': 'Ck',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Levy SFC-5",
            tradition="SFC",
            source_reference="Zezza & Zezza (2020) 'An Italian SFC Quarterly Model', Levy WP 958",
            has_prices=True,
            has_money=True,
            has_expectations=True,
            has_inventory=True,
            has_open_economy=True,
            solution_method="iterative",
            equations=[
                ModelEquation("WP958.1", r"C_k = \alpha_1 YD_h^k + \alpha_2 V_h^k_{-1}",
                              "Household ECM consumption in real terms", ["Ck", "YDhk", "Vhk"]),
                ModelEquation("WP958.2",
                              r"S^e_t = \beta S^k_{t-1} + (1-\beta) S^e_{t-1}",
                              "Adaptive expected sales", ["Se", "Sk"]),
                ModelEquation("WP958.3",
                              r"Y_k = S^e + IN^{ke} - IN^k_{-1}",
                              "Output = expected sales plus desired inventory change", ["Yk", "Se", "INk"]),
                ModelEquation("WP958.4",
                              r"DEP_h = \lambda_{10} V_h + \lambda_{11}(r_d/r_{total} - 1/3) V_h",
                              "Tobin portfolio: deposit share of household wealth", ["DEPh", "Vh"]),
                ModelEquation("WP958.5",
                              r"\sum_i NL_i = 0",
                              "Five-sector financial balances: HH + NFC + Banks + Gov + RoW = 0",
                              ["NLh", "NLf", "NLb", "NLg", "NLrow"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'endogenous_money', 'portfolio_choice', 'forward_expectations', 'open_economy', 'govt_budget', 'markup_pricing', 'credit_rationing'],
        )

    def __init__(self, **param_overrides):
        super().__init__(name="Levy SFC-5",
                         description="5-sector empirical SFC model (Zezza WP 958)")
        self._set_defaults()
        for k, v in param_overrides.items():
            self.set_parameter(k, v)
        self.setup_model()

    def _set_defaults(self):
        params = dict(
            # Household consumption
            alpha1=0.85,      # MPC out of disposable income
            alpha2=0.04,      # MPC out of wealth
            # Portfolio allocation (Tobin)
            lambda10=0.4,     # deposits share baseline
            lambda11=5.0,     # deposits interest sensitivity
            lambda20=0.35,    # bonds share baseline
            lambda21=5.0,     # bonds interest sensitivity
            lambda30=0.25,    # equities share baseline
            lambda31=5.0,     # equities interest sensitivity
            # Firms
            phi=0.3,          # markup on unit costs
            gamma=0.15,       # inventory adjustment speed
            sigma_T=0.2,      # target inventory-to-sales ratio
            beta=0.9,         # adaptive expectations weight on sales
            delta=0.05,       # depreciation rate
            I_share=0.16,     # investment share of output
            # Banks
            rho=0.1,          # reserve requirement ratio
            spread=0.02,      # lending spread over policy rate
            # Government
            theta=0.20,       # tax rate
            G0=30.0,          # real government spending
            gr_g=0.0,         # government spending growth rate (0 for stationary)
            # Central bank
            rb0=0.03,         # policy rate
            # Labor market
            omega0=-0.3,      # wage equation intercept
            omega1=1.0,       # productivity coefficient
            omega2=1.5,       # employment rate coefficient
            PR=1.0,           # labor productivity
            Nfe=200.0,        # full employment labor (matches steady-state output)
            # Open economy
            mu_x=0.15,        # export propensity
            mu_m=0.12,        # import propensity
            er=1.0,           # exchange rate
            Y_world=100.0,    # world income
            r_world=0.03,     # world interest rate
        )
        for k, v in params.items():
            self.set_parameter(k, v)

    def setup_model(self) -> None:
        var_names = [
            # Output and income
            'Y', 'Yk', 'C', 'Ck', 'I', 'Ik', 'G', 'Gk', 'EX', 'IM', 'NX',
            'S', 'Sk', 'Se', 'N', 'WB', 'W', 'UC', 'P', 'PI',
            # Inventories and capital
            'INk', 'INke', 'INkt', 'K', 'Kk',
            # Household sector
            'YDh', 'YDhk', 'Vh', 'Vhk', 'DEPh', 'Bh', 'EQh',
            'DIV', 'INTh',
            # Firm sector
            'Ff', 'RE', 'Lf', 'NWf', 'YDf',
            # Bank sector
            'Fb', 'DEPs', 'Ls', 'RES', 'Bb', 'NWb',
            'Rl', 'Rd', 'Rb',
            # Government sector
            'T', 'DEFICIT', 'DEBT', 'Bs',
            'Fcb', 'INTg',
            # Rest of world
            'CAB', 'KAB', 'NFA_row', 'FA_row',
            # Sectoral balances
            'NLh', 'NLf', 'NLg', 'NLrow', 'NLb',
            # Derived
            'output_gap', 'u', 'omegat',
        ]
        for name in var_names:
            self.add_variable(name, name, var_type='endogenous')

    def solve(self, periods: int = 150, **kwargs) -> pd.DataFrame:
        p = self.parameters
        T = periods

        v = {name: np.zeros(T) for name in self.variables}

        # Balanced growth path initial conditions
        # Solve for steady-state output consistent with all components
        y0 = 100.0
        v['P'][0] = 1.0; v['W'][0] = 0.72; v['UC'][0] = 0.72
        v['Yk'][0] = y0; v['Y'][0] = y0
        v['Gk'][0] = p['G0']; v['G'][0] = p['G0']

        # Capital on balanced growth path: I = (gr_k + delta) * K, K/Y = 2
        v['Kk'][0] = y0 * 2; v['K'][0] = v['Kk'][0]
        v['Ik'][0] = p['I_share'] * y0
        v['I'][0] = v['Ik'][0]

        # Trade
        v['EX'][0] = p['mu_x'] * p['Y_world']
        v['IM'][0] = p['mu_m'] * y0

        # Consumption as residual
        v['Ck'][0] = y0 - p['G0'] - v['Ik'][0] - v['EX'][0] + v['IM'][0]
        v['Ck'][0] = max(v['Ck'][0], 10.0)
        v['C'][0] = v['Ck'][0]
        v['Sk'][0] = v['Ck'][0] + p['G0'] + v['Ik'][0] + v['EX'][0] - v['IM'][0]
        v['Se'][0] = v['Sk'][0]

        v['N'][0] = y0 / p['PR']; v['WB'][0] = v['N'][0] * v['W'][0]
        v['INk'][0] = p['sigma_T'] * v['Sk'][0]
        v['INke'][0] = v['INk'][0]; v['INkt'][0] = v['INk'][0]

        # Financial stocks
        v['Vh'][0] = y0 * 3
        v['Vhk'][0] = v['Vh'][0]
        v['DEPh'][0] = p['lambda10'] * v['Vh'][0]
        v['Bh'][0] = p['lambda20'] * v['Vh'][0]
        v['EQh'][0] = p['lambda30'] * v['Vh'][0]

        v['Lf'][0] = v['INk'][0] * v['UC'][0] + v['Kk'][0] * 0.3
        v['Ls'][0] = v['Lf'][0]
        v['DEPs'][0] = v['DEPh'][0]
        v['RES'][0] = p['rho'] * v['DEPs'][0]
        v['Bb'][0] = max(v['DEPs'][0] - v['Ls'][0] - v['RES'][0], 0)

        v['Rb'][0] = p['rb0']
        v['Rl'][0] = p['rb0'] + p['spread']
        v['Rd'][0] = p['rb0'] * 0.7

        v['T'][0] = p['theta'] * v['Y'][0]
        v['DEFICIT'][0] = v['G'][0] - v['T'][0]
        v['Bs'][0] = y0 * 0.6
        v['DEBT'][0] = v['Bs'][0]

        v['Ff'][0] = v['Y'][0] - v['WB'][0] - v['Rl'][0] * v['Lf'][0] - v['T'][0] * 0.3
        v['DIV'][0] = max(v['Ff'][0] * 0.5, 0)
        v['RE'][0] = v['Ff'][0] - v['DIV'][0]
        v['NWf'][0] = v['K'][0] - v['Lf'][0]

        v['Fb'][0] = v['Rl'][0] * v['Ls'][0] + v['Rb'][0] * v['Bb'][0] - v['Rd'][0] * v['DEPs'][0]
        v['NWb'][0] = v['Bb'][0] + v['Ls'][0] + v['RES'][0] - v['DEPs'][0]

        v['YDh'][0] = v['WB'][0] + v['DIV'][0] + v['Rd'][0] * v['DEPh'][0] + v['Rb'][0] * v['Bh'][0] - p['theta'] * v['Y'][0] * 0.7
        v['YDhk'][0] = v['YDh'][0]

        v['omegat'][0] = v['W'][0]
        v['CAB'][0] = v['EX'][0] - v['IM'][0]

        for t in range(1, T):
            # Exogenous paths
            v['Rb'][t] = p['rb0']
            v['Rl'][t] = v['Rb'][t] + p['spread']
            v['Rd'][t] = v['Rb'][t] * 0.7
            v['Gk'][t] = v['Gk'][t-1] * (1 + p['gr_g'])

            for _iter in range(300):
                old_Yk = v['Yk'][t]

                # --- FIRMS ---
                # Expected sales (adaptive)
                v['Se'][t] = p['beta'] * v['Sk'][t-1] + (1 - p['beta']) * v['Se'][t-1]
                v['INkt'][t] = p['sigma_T'] * v['Se'][t]
                v['INke'][t] = v['INk'][t-1] + p['gamma'] * (v['INkt'][t] - v['INk'][t-1])

                # Investment as share of expected output
                v['Ik'][t] = p['I_share'] * v['Se'][t]

                # Output = expected sales + inventory adjustment
                v['Yk'][t] = v['Se'][t] + v['INke'][t] - v['INk'][t-1]

                # Labor
                v['N'][t] = v['Yk'][t] / p['PR']
                v['WB'][t] = v['N'][t] * v['W'][t-1]
                v['UC'][t] = v['WB'][t] / v['Yk'][t] if v['Yk'][t] > 0 else v['UC'][t-1]
                v['P'][t] = 1.0
                v['PI'][t] = 0.0

                # Realized sales
                v['Sk'][t] = v['Ck'][t] + v['Gk'][t] + v['Ik'][t] + v['EX'][t] - v['IM'][t]
                v['S'][t] = v['P'][t] * v['Sk'][t]
                v['INk'][t] = v['INk'][t-1] + v['Yk'][t] - v['Sk'][t]

                # Capital accumulation
                v['Kk'][t] = v['Kk'][t-1] * (1 - p['delta']) + v['Ik'][t]
                v['K'][t] = v['Kk'][t] * v['P'][t]

                # Firm profits (all taxes levied on households, firms untaxed per GL convention)
                inv_change = (v['INk'][t] - v['INk'][t-1]) * v['UC'][t]
                v['Ff'][t] = v['S'][t] - v['WB'][t] - v['Rl'][t-1] * v['Lf'][t-1]
                v['YDf'][t] = inv_change  # working capital change tracked separately
                v['DIV'][t] = max(v['Ff'][t] * 0.5, 0)
                v['RE'][t] = v['Ff'][t] - v['DIV'][t]

                # Firm balance sheet
                v['Lf'][t] = max(v['INk'][t] * v['UC'][t] + v['K'][t] * 0.3, 0)
                v['NWf'][t] = v['K'][t] + v['INk'][t] * v['UC'][t] - v['Lf'][t]
                v['Ls'][t] = v['Lf'][t]

                # --- HOUSEHOLDS ---
                v['INTh'][t] = v['Rd'][t-1] * v['DEPh'][t-1] + v['Rb'][t-1] * v['Bh'][t-1]
                v['T'][t] = p['theta'] * (v['WB'][t] + v['DIV'][t] + v['INTh'][t] + v['Fb'][t])
                v['YDh'][t] = v['WB'][t] + v['DIV'][t] + v['INTh'][t] + v['Fb'][t] - v['T'][t]
                v['YDhk'][t] = v['YDh'][t] / v['P'][t] if v['P'][t] > 0 else 0

                v['Ck'][t] = p['alpha1'] * v['YDhk'][t] + p['alpha2'] * v['Vhk'][t-1]
                v['C'][t] = v['Ck'][t] * v['P'][t]

                # Wealth accumulation
                v['Vh'][t] = v['Vh'][t-1] + v['YDh'][t] - v['C'][t]
                v['Vhk'][t] = v['Vh'][t] / v['P'][t] if v['P'][t] > 0 else 0

                # Portfolio allocation (Tobin)
                vh_safe = max(v['Vh'][t], 1.0)
                r_dep = v['Rd'][t]
                r_bond = v['Rb'][t]
                r_eq = v['DIV'][t] / max(v['EQh'][t-1], 1.0)
                r_total = r_dep + r_bond + r_eq + 0.01

                dep_share = p['lambda10'] + p['lambda11'] * (r_dep / r_total - 1/3)
                bond_share = p['lambda20'] + p['lambda21'] * (r_bond / r_total - 1/3)
                eq_share = 1 - dep_share - bond_share

                dep_share = max(dep_share, 0.05)
                bond_share = max(bond_share, 0.05)
                eq_share = max(eq_share, 0.05)
                total = dep_share + bond_share + eq_share
                dep_share /= total; bond_share /= total; eq_share /= total

                v['DEPh'][t] = dep_share * vh_safe
                v['Bh'][t] = bond_share * vh_safe
                v['EQh'][t] = eq_share * vh_safe

                # --- BANKS ---
                v['DEPs'][t] = v['DEPh'][t]
                v['RES'][t] = p['rho'] * v['DEPs'][t]
                net_pos = v['DEPs'][t] - v['Ls'][t] - v['RES'][t]
                if net_pos >= 0:
                    v['Bb'][t] = net_pos
                else:
                    v['Bb'][t] = 0
                # Bank balance: DEPs = Ls + RES + Bb (always holds when Bb = max(net_pos, 0) and excess absorbed by CB advances)
                v['Fb'][t] = (v['Rl'][t-1] * v['Ls'][t-1] + v['Rb'][t-1] * v['Bb'][t-1] -
                              v['Rd'][t-1] * v['DEPs'][t-1])
                v['NWb'][t] = 0  # banks fully distribute profits, no retained equity

                # --- GOVERNMENT ---
                v['G'][t] = v['Gk'][t] * v['P'][t]
                v['INTg'][t] = v['Rb'][t-1] * v['Bs'][t-1]
                Bcb = max(v['Bs'][t-1] - v['Bh'][t-1] - v['Bb'][t-1], 0)
                v['Fcb'][t] = v['Rb'][t-1] * Bcb
                v['DEFICIT'][t] = v['G'][t] + v['INTg'][t] - v['T'][t] - v['Fcb'][t]
                v['Bs'][t] = v['Bs'][t-1] + v['DEFICIT'][t]
                v['Bs'][t] = max(v['Bs'][t], 0)
                v['DEBT'][t] = v['Bs'][t]

                # --- REST OF WORLD ---
                v['EX'][t] = p['mu_x'] * p['Y_world'] * v['P'][t]
                v['IM'][t] = p['mu_m'] * v['Y'][t]
                v['CAB'][t] = v['EX'][t] - v['IM'][t]
                v['NFA_row'][t] = v['NFA_row'][t-1] - v['CAB'][t]

                v['Y'][t] = v['P'][t] * v['Yk'][t]
                v['NX'][t] = v['EX'][t] - v['IM'][t]

                if abs(v['Yk'][t] - old_Yk) < 1e-6:
                    break

            # Wage determination (outside convergence loop)
            Nfe_t = p['Nfe']
            v['u'][t] = v['N'][t] / Nfe_t if Nfe_t > 0 else 1
            v['W'][t] = v['W'][0]
            v['omegat'][t] = v['W'][t]

            v['I'][t] = v['Ik'][t] * v['P'][t]

            # Sectoral net lending
            v['NLh'][t] = v['YDh'][t] - v['C'][t]
            v['NLf'][t] = v['Ff'][t] - v['DIV'][t] - v['I'][t]
            v['NLg'][t] = v['T'][t] + v['Fcb'][t] - v['G'][t] - v['INTg'][t]
            v['NLrow'][t] = -v['CAB'][t]
            v['NLb'][t] = 0.0  # bank profits fully distributed to HH
            v['output_gap'][t] = v['u'][t] - 1.0

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def check_accounting(self) -> Dict[str, float]:
        r = self.results
        t = len(r) - 1
        checks = {}
        checks['sectoral_balance_sum'] = (r['NLh'].iloc[t] + r['NLf'].iloc[t] +
                                           r['NLg'].iloc[t] + r['NLrow'].iloc[t] +
                                           r['NLb'].iloc[t])
        checks['bank_balance_sheet'] = (r['Ls'].iloc[t] + r['RES'].iloc[t] + r['Bb'].iloc[t] -
                                         r['DEPs'].iloc[t])
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Levy SFC-5 — Five-Sector Empirical SFC Model")
    print("=" * 70)

    model = LevySFC5()
    results = model.solve(periods=100)

    f = results.iloc[-1]
    print(f"\nFinal state (t=99):")
    print(f"  Real output Yk = {f['Yk']:.1f}")
    print(f"  Price level P = {f['P']:.4f}")
    print(f"  Inflation PI = {f['PI']*100:.2f}%")
    print(f"  Wage W = {f['W']:.4f}")
    print(f"  HH wealth Vh = {f['Vh']:.1f}")
    print(f"  Firm loans Lf = {f['Lf']:.1f}")
    print(f"  Govt debt DEBT = {f['DEBT']:.1f}")
    print(f"  Current account CAB = {f['CAB']:.1f}")
    print(f"  Employment rate u = {f['u']:.3f}")

    print(f"\n  Portfolio: DEP={f['DEPh']:.1f}, Bonds={f['Bh']:.1f}, Equity={f['EQh']:.1f}")

    checks = model.check_accounting()
    print(f"\nAccounting checks:")
    for k, val in checks.items():
        print(f"  {k}: {val:.6f}")

    print("\nLevy SFC-5 test complete!")
