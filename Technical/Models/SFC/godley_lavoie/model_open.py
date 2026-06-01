"""
Model OPEN - Open Economy (2 Countries)
=========================================

Godley & Lavoie (2012) Chapter 6.
Two-country model with trade, exchange rates, gold reserves, and
portfolio choice between cash and government bills.

Sectors per country: Households, Government, Central Bank
Assets: Cash (H), Government bills (B), Gold reserves (OR)
Key: Trade balance affects gold reserves of central banks.

Reference: kennt/monetary-economics Chapter 6 Model OPEN.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ModelOPEN(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'YN', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'CN',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model OPEN",
            tradition="SFC",
            source_reference="Godley & Lavoie (2012) Monetary Economics, Chapter 6",
            has_prices=False,
            has_money=True,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=True,
            solution_method="iterative",
            equations=[
                ModelEquation("6.1", r"IM_N = \mu_N Y_N",
                              "North imports proportional to North GDP", ["IMN", "YN"]),
                ModelEquation("6.2", r"X_N = IM_S / XR",
                              "North exports = South imports converted by exchange rate XR",
                              ["XN", "IMS", "XR"]),
                ModelEquation("6.3", r"Y_i = C_i + G_i + X_i - IM_i",
                              "GDP identity for each country", ["YN", "YS", "CN", "CS"]),
                ModelEquation("6.4", r"B^h_i = V_i (\lambda_{0i} + \lambda_{1i} R_i - \lambda_{2i} YD_i/V_i)",
                              "Tobin portfolio: household bill demand as fraction of wealth",
                              ["BhN", "BhS", "VN", "VS"]),
                ModelEquation("6.5", r"\Delta OR_i = (\Delta H^s_i - \Delta B^{cb}_i) / P^g_i",
                              "Gold-reserve change balances central-bank balance sheet",
                              ["ORN", "ORS", "PgN", "PgS"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'portfolio_choice', 'open_economy', 'govt_budget', 'central_bank'],
        )

    def __init__(self, **kwargs):
        super().__init__(name="Model OPEN", description="Open economy 2-country (GL Ch 6)")

        defaults = dict(
            alpha1N=0.6, alpha1S=0.7, alpha2N=0.4, alpha2S=0.3,
            lambda0N=0.635, lambda0S=0.67,
            lambda1N=5.0, lambda1S=6.0,
            lambda2N=0.01, lambda2S=0.07,
            muN=0.18781, muS=0.18781,
            thetaN=0.2, thetaS=0.2,
            GN=20.0, GS=20.0,
            Pgbar=1.0, RbarN=0.025, RbarS=0.025, XRbar=1.0,
        )
        defaults.update(kwargs)
        for k, v in defaults.items():
            self.set_parameter(k, v)
        self.setup_model()

    def setup_model(self) -> None:
        for sfx in ['N', 'S']:
            for name, desc in [
                (f'Y{sfx}', f'GDP {sfx}'), (f'C{sfx}', f'Consumption {sfx}'),
                (f'YD{sfx}', f'Disposable income {sfx}'), (f'T{sfx}', f'Taxes {sfx}'),
                (f'V{sfx}', f'Household wealth {sfx}'),
                (f'Bh{sfx}', f'Bills held by HH {sfx}'), (f'Bs{sfx}', f'Bill supply {sfx}'),
                (f'Bcb{sfx}', f'Bills held by CB {sfx}'),
                (f'Hh{sfx}', f'Cash held by HH {sfx}'), (f'Hs{sfx}', f'Cash supply {sfx}'),
                (f'IM{sfx}', f'Imports {sfx}'), (f'X{sfx}', f'Exports {sfx}'),
                (f'OR{sfx}', f'Gold reserves {sfx}'), (f'Pg{sfx}', f'Gold price {sfx}'),
                (f'R{sfx}', f'Interest rate {sfx}'),
            ]:
                self.add_variable(name, desc, var_type='endogenous')
        self.add_variable('XR', 'Exchange rate', var_type='endogenous')

    def solve(self, periods: int = 80, **kwargs) -> pd.DataFrame:
        p = self.parameters

        # Initialize arrays
        v = {k: np.zeros(periods) for k in [
            'YN','YS','CN','CS','YDN','YDS','TN','TS','VN','VS',
            'BhN','BhS','BsN','BsS','BcbN','BcbS',
            'HhN','HhS','HsN','HsS',
            'IMN','IMS','XN','XS','ORN','ORS','PgN','PgS','RN','RS','XR'
        ]}

        # Initial values (from notebook steady state)
        init = kwargs.get('init', {})
        v['VN'][0] = init.get('VN', 86.487); v['VS'][0] = init.get('VS', 86.487)
        v['BhN'][0] = init.get('BhN', 64.865); v['BhS'][0] = init.get('BhS', 64.865)
        v['BsN'][0] = init.get('BsN', 76.486); v['BsS'][0] = init.get('BsS', 76.486)
        v['BcbN'][0] = init.get('BcbN', 11.622); v['BcbS'][0] = init.get('BcbS', 11.622)
        v['ORN'][0] = init.get('ORN', 10.0); v['ORS'][0] = init.get('ORS', 10.0)
        v['RN'][0] = p['RbarN']; v['RS'][0] = p['RbarS']
        v['XR'][0] = p['XRbar']
        v['HhN'][0] = v['VN'][0] - v['BhN'][0]
        v['HhS'][0] = v['VS'][0] - v['BhS'][0]
        v['HsN'][0] = v['HhN'][0]; v['HsS'][0] = v['HhS'][0]
        v['PgN'][0] = p['Pgbar']; v['PgS'][0] = p['Pgbar'] * p['XRbar']

        for t in range(1, periods):
            v['XR'][t] = p['XRbar']
            v['RN'][t] = p['RbarN']
            v['RS'][t] = p['RbarS']
            v['PgN'][t] = p['Pgbar']
            v['PgS'][t] = v['PgN'][t] * v['XR'][t]

            for _iter in range(300):
                old_YN, old_YS = v['YN'][t], v['YS'][t]

                # Trade
                v['IMN'][t] = p['muN'] * v['YN'][t]
                v['IMS'][t] = p['muS'] * v['YS'][t]
                v['XN'][t] = v['IMS'][t] / v['XR'][t]
                v['XS'][t] = v['IMN'][t] * v['XR'][t]

                # Income
                v['YDN'][t] = v['YN'][t] - v['TN'][t] + v['RN'][t-1] * v['BhN'][t-1]
                v['YDS'][t] = v['YS'][t] - v['TS'][t] + v['RS'][t-1] * v['BhS'][t-1]
                v['TN'][t] = p['thetaN'] * (v['YN'][t] + v['RN'][t-1] * v['BhN'][t-1])
                v['TS'][t] = p['thetaS'] * (v['YS'][t] + v['RS'][t-1] * v['BhS'][t-1])
                v['YDN'][t] = v['YN'][t] - v['TN'][t] + v['RN'][t-1] * v['BhN'][t-1]
                v['YDS'][t] = v['YS'][t] - v['TS'][t] + v['RS'][t-1] * v['BhS'][t-1]

                # Consumption
                v['CN'][t] = p['alpha1N'] * v['YDN'][t] + p['alpha2N'] * v['VN'][t-1]
                v['CS'][t] = p['alpha1S'] * v['YDS'][t] + p['alpha2S'] * v['VS'][t-1]

                # GDP
                v['YN'][t] = v['CN'][t] + p['GN'] + v['XN'][t] - v['IMN'][t]
                v['YS'][t] = v['CS'][t] + p['GS'] + v['XS'][t] - v['IMS'][t]

                if abs(v['YN'][t] - old_YN) + abs(v['YS'][t] - old_YS) < 1e-8:
                    break

            # Wealth accumulation
            v['VN'][t] = v['VN'][t-1] + v['YDN'][t] - v['CN'][t]
            v['VS'][t] = v['VS'][t-1] + v['YDS'][t] - v['CS'][t]

            # Portfolio
            vn_safe = max(v['VN'][t], 1e-6)
            vs_safe = max(v['VS'][t], 1e-6)
            v['BhN'][t] = vn_safe * (p['lambda0N'] + p['lambda1N'] * v['RN'][t] - p['lambda2N'] * (v['YDN'][t] / vn_safe))
            v['BhS'][t] = vs_safe * (p['lambda0S'] + p['lambda1S'] * v['RS'][t] - p['lambda2S'] * (v['YDS'][t] / vs_safe))
            v['HhN'][t] = v['VN'][t] - v['BhN'][t]
            v['HhS'][t] = v['VS'][t] - v['BhS'][t]
            v['HsN'][t] = v['HhN'][t]
            v['HsS'][t] = v['HhS'][t]

            # Government budget
            v['BsN'][t] = v['BsN'][t-1] + (p['GN'] + v['RN'][t-1] * v['BsN'][t-1]) - (v['TN'][t] + v['RN'][t-1] * v['BcbN'][t-1])
            v['BsS'][t] = v['BsS'][t-1] + (p['GS'] + v['RS'][t-1] * v['BsS'][t-1]) - (v['TS'][t] + v['RS'][t-1] * v['BcbS'][t-1])
            v['BcbN'][t] = v['BsN'][t] - v['BhN'][t]
            v['BcbS'][t] = v['BsS'][t] - v['BhS'][t]

            # Gold reserves
            dHsN = v['HsN'][t] - v['HsN'][t-1]
            dBcbN = v['BcbN'][t] - v['BcbN'][t-1]
            v['ORN'][t] = v['ORN'][t-1] + (dHsN - dBcbN) / v['PgN'][t] if v['PgN'][t] > 0 else v['ORN'][t-1]
            dHsS = v['HsS'][t] - v['HsS'][t-1]
            dBcbS = v['BcbS'][t] - v['BcbS'][t-1]
            v['ORS'][t] = v['ORS'][t-1] + (dHsS - dBcbS) / v['PgS'][t] if v['PgS'][t] > 0 else v['ORS'][t-1]

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def trade_balance(self, country: str = 'S') -> pd.Series:
        r = self.results
        if country == 'S':
            return r['XS'] - r['IMS']
        return r['XN'] - r['IMN']


if __name__ == "__main__":
    print("=" * 70)
    print("Model OPEN — Open Economy 2-Country (GL Chapter 6)")
    print("=" * 70)

    model = ModelOPEN()
    results = model.solve(periods=80)

    f = results.iloc[-1]
    print(f"\nSteady state:")
    print(f"  North: YN={f['YN']:.1f}, CN={f['CN']:.1f}, VN={f['VN']:.1f}")
    print(f"  South: YS={f['YS']:.1f}, CS={f['CS']:.1f}, VS={f['VS']:.1f}")
    print(f"  Trade: XN-IMN={f['XN']-f['IMN']:.3f}, XS-IMS={f['XS']-f['IMS']:.3f}")

    print("\n--- Shock: South import propensity muS rises 0.188 -> 0.208 ---")
    model2 = ModelOPEN(muS=0.20781)
    r2 = model2.solve(periods=80)
    f2 = r2.iloc[-1]
    print(f"  New YN={f2['YN']:.1f} (was {f['YN']:.1f}), YS={f2['YS']:.1f} (was {f['YS']:.1f})")
    print(f"  South trade balance: {f2['XS']-f2['IMS']:.2f}")

    print("\nModel OPEN test complete!")
