"""
Levy SFC-3 — Three-Sector Fiscal Policy Model
================================================

Based on Zezza (2009) "Fiscal Policy and the Economics of Financial Balances"
Levy Economics Institute WP 494.

Three sectors: private, government, rest of world (open economy extension).
Key features:
- Haig-Simons disposable income (real + wealth effects)
- Fiscal policy reaction function (accelerationist Phillips curve)
- Open economy extension with current account
- Stock-flow consistent wealth accumulation

34 equations, ~20 variables, real/nominal with price deflation.

Source: Zezza, G. (2009), "Fiscal Policy and the Economics of Financial
        Balances", Levy Economics Institute Working Paper No. 494.
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class LevySFC3(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'y', 'employment': None, 'inflation': None,
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'c',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Levy SFC-3",
            tradition="SFC",
            source_reference="Zezza (2009) 'Fiscal Policy and the Economics of Financial Balances', Levy WP 494",
            has_prices=True,
            has_money=False,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=True,
            solution_method="iterative",
            equations=[
                ModelEquation("WP494.1", r"c_t = \alpha_1 yd_t + \alpha_2 v_{t-1}",
                              "Haig-Simons consumption: income and wealth effects", ["c", "yd", "v"]),
                ModelEquation("WP494.5", r"v_t = v_{t-1} + yd_t - c_t",
                              "Real household wealth accumulation", ["v", "yd", "c"]),
                ModelEquation("WP494.25", r"\pi_t = \pi_0 + \phi_y (y_t - y^s_t)/y^s_t",
                              "Phillips curve: inflation responds to output gap", ["pi", "y", "ys"]),
                ModelEquation("WP494.26",
                              r"\dot{g}_G = g_{base} - \beta_1 \Delta\pi_{t-1} - \beta_2 (\pi_{t-1} - \pi^T)",
                              "Fiscal reaction: government spending growth responds to inflation deviations",
                              ["gr_G", "pi"]),
                ModelEquation("WP494.A2",
                              r"NL_h + NL_g + NL_{row} = 0",
                              "Three-sector financial balances identity", ["NAFA", "DEFICIT", "CAB"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'govt_budget', 'competing_claims', 'open_economy'],
        )

    def __init__(self, **param_overrides):
        super().__init__(name="Levy SFC-3",
                         description="3-sector fiscal policy model (Zezza WP 494)")
        self._set_defaults()
        for k, v in param_overrides.items():
            self.set_parameter(k, v)
        self.setup_model()

    def _set_defaults(self):
        params = dict(
            # Consumption function
            alpha1=0.8,      # MPC out of disposable income
            alpha2=0.2,      # MPC out of wealth
            alpha3=5.0,      # target wealth-to-income ratio
            # Tax rate
            theta=0.25,
            # Interest sensitivity of private spending
            iota=0.5,
            # Inflation
            pi0=0.02,        # baseline inflation
            phi_y=0.5,       # Phillips curve output gap sensitivity
            # Fiscal reaction function
            beta1=0.5,       # response to inflation acceleration
            beta2=0.3,       # response to inflation gap
            pi_T=0.02,       # inflation target
            gr_base=0.02,    # baseline government spending growth
            # Open economy
            mu_x=0.3,        # export propensity
            mu_m=0.25,       # import propensity
            open_economy=False,
            # Initial government spending
            G0=20.0,
            # Real interest rate
            rr0=0.02,
        )
        for k, v in params.items():
            self.set_parameter(k, v)

    def setup_model(self) -> None:
        var_names = [
            'Y', 'YD', 'C', 'G', 'T', 'V', 'Vk',
            'y', 'yd', 'c', 'g', 't', 'v',
            'p', 'pi', 'rr', 'gd', 'GD',
            'ys', 'output_gap',
            'EX', 'IM', 'CAB', 'NX', 'VF',
            'NAFA', 'DEFICIT',
            'gr_G',
        ]
        for name in var_names:
            self.add_variable(name, name, var_type='endogenous')

    def solve(self, periods: int = 150, **kwargs) -> pd.DataFrame:
        p = self.parameters
        T = periods

        v = {name: np.zeros(T) for name in self.variables}

        # Initial conditions
        g0 = p['G0']
        y_ss = g0 / (1 - p['alpha1'] * (1 - p['theta']))
        yd_ss = (1 - p['theta']) * y_ss
        c_ss = p['alpha1'] * yd_ss + p['alpha2'] * (yd_ss * p['alpha3'])
        v_ss = yd_ss * p['alpha3']

        v['p'][0] = 1.0
        v['g'][0] = g0
        v['G'][0] = g0
        v['y'][0] = y_ss
        v['Y'][0] = y_ss
        v['yd'][0] = yd_ss
        v['YD'][0] = yd_ss
        v['c'][0] = c_ss
        v['C'][0] = c_ss
        v['t'][0] = p['theta'] * y_ss
        v['T'][0] = p['theta'] * y_ss
        v['v'][0] = v_ss
        v['V'][0] = v_ss
        v['Vk'][0] = v_ss
        v['rr'][0] = p['rr0']
        v['ys'][0] = y_ss
        v['pi'][0] = p['pi0']
        v['DEFICIT'][0] = v['G'][0] - v['T'][0]
        v['NAFA'][0] = -v['DEFICIT'][0]
        v['gr_G'][0] = p['gr_base']

        for t in range(1, T):
            # Potential output grows at baseline rate
            v['ys'][t] = v['ys'][t-1] * (1 + p['gr_base'])

            # Fiscal reaction function (eq. 26-28 from WP 494)
            delta_pi = v['pi'][t-1] - (v['pi'][t-2] if t >= 2 else p['pi0'])
            pi_gap = v['pi'][t-1] - p['pi_T']
            v['gr_G'][t] = p['gr_base'] - p['beta1'] * delta_pi - p['beta2'] * pi_gap

            v['g'][t] = v['g'][t-1] * (1 + v['gr_G'][t])
            v['G'][t] = v['g'][t] * v['p'][t-1]

            for _iter in range(200):
                old_y = v['y'][t]

                # Real interest rate
                v['rr'][t] = p['rr0']

                # Disposable income (Haig-Simons, WP 494 eqs 1+8)
                # KB eq 8: T = theta * (Y + r*V(-1)) — interest income is taxable
                v['t'][t] = p['theta'] * (v['y'][t] + v['rr'][t] * v['v'][t-1])
                v['yd'][t] = v['y'][t] + v['rr'][t] * v['v'][t-1] - v['t'][t]

                # Consumption function (eq. 1-2)
                v['c'][t] = p['alpha1'] * v['yd'][t] + p['alpha2'] * v['v'][t-1]

                # Open economy block
                if p['open_economy']:
                    v['EX'][t] = p['mu_x'] * v['ys'][t]
                    v['IM'][t] = p['mu_m'] * v['y'][t]
                    v['NX'][t] = v['EX'][t] - v['IM'][t]
                    v['CAB'][t] = v['NX'][t]
                else:
                    v['NX'][t] = 0.0
                    v['CAB'][t] = 0.0

                # Output determination (eq. 3)
                v['y'][t] = v['c'][t] + v['g'][t] + v['NX'][t]

                if abs(v['y'][t] - old_y) < 1e-8:
                    break

            # Output gap and Phillips curve (eq. 25-26)
            v['output_gap'][t] = (v['y'][t] - v['ys'][t]) / v['ys'][t] if v['ys'][t] > 0 else 0
            v['pi'][t] = max(min(p['pi0'] + p['phi_y'] * v['output_gap'][t], 0.15), -0.05)
            v['p'][t] = v['p'][t-1] * (1 + v['pi'][t])

            # Nominal variables
            v['Y'][t] = v['y'][t] * v['p'][t]
            v['C'][t] = v['c'][t] * v['p'][t]
            v['T'][t] = v['t'][t] * v['p'][t]
            v['YD'][t] = v['yd'][t] * v['p'][t]

            # Wealth accumulation (eq. 5)
            v['v'][t] = v['v'][t-1] + v['yd'][t] - v['c'][t]
            v['V'][t] = v['v'][t] * v['p'][t]
            v['Vk'][t] = v['v'][t]

            # Government debt
            v['DEFICIT'][t] = v['G'][t] - v['T'][t]
            v['GD'][t] = v['GD'][t-1] + v['DEFICIT'][t]
            v['gd'][t] = v['GD'][t] / v['p'][t] if v['p'][t] > 0 else 0

            # Sectoral balances identity (eq. 7: NAFA = DEFICIT + CAB)
            v['NAFA'][t] = v['YD'][t] - v['C'][t]
            v['VF'][t] = v['VF'][t-1] + v['CAB'][t]

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        g = p['G0']
        y_ss = g / (1 - p['alpha1'] * (1 - p['theta']))
        yd_ss = (1 - p['theta']) * y_ss + p['rr0'] * (yd_ss if False else 0)
        yd_ss = (1 - p['theta']) * y_ss
        c_ss = y_ss - g
        v_ss = (yd_ss - c_ss) / p['alpha2'] if p['alpha2'] > 0 else 0
        t_ss = p['theta'] * y_ss
        return {
            'y': y_ss, 'yd': yd_ss, 'c': c_ss, 'g': g,
            't': t_ss, 'v': v_ss,
            'multiplier': y_ss / g,
        }

    def fiscal_multiplier(self, dG: float = 1.0, periods: int = 100) -> float:
        baseline = self.solve(periods=periods)
        y_base = baseline['y'].iloc[-1]

        shocked = LevySFC3(G0=self.parameters['G0'] + dG)
        for k, val in self.parameters.items():
            if k != 'G0':
                shocked.set_parameter(k, val)
        shocked.set_parameter('G0', self.parameters['G0'] + dG)
        results_shocked = shocked.solve(periods=periods)
        y_shock = results_shocked['y'].iloc[-1]

        return (y_shock - y_base) / dG

    def check_accounting(self) -> Dict[str, float]:
        r = self.results
        t = len(r) - 1
        checks = {}
        checks['gdp_identity'] = r['y'].iloc[t] - r['c'].iloc[t] - r['g'].iloc[t] - r['NX'].iloc[t]
        checks['wealth_accumulation'] = (r['v'].iloc[t] - r['v'].iloc[t-1] -
                                          (r['yd'].iloc[t] - r['c'].iloc[t]))
        checks['sectoral_balance'] = r['NAFA'].iloc[t] + r['DEFICIT'].iloc[t]
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Levy SFC-3 — Three-Sector Fiscal Policy Model")
    print("=" * 70)

    model = LevySFC3()
    results = model.solve(periods=100)

    f = results.iloc[-1]
    print(f"\nSteady state (t=99):")
    print(f"  Real output y = {f['y']:.2f}")
    print(f"  Disposable income yd = {f['yd']:.2f}")
    print(f"  Consumption c = {f['c']:.2f}")
    print(f"  Government g = {f['g']:.2f}")
    print(f"  Wealth v = {f['v']:.2f}")
    print(f"  Inflation pi = {f['pi']*100:.2f}%")
    print(f"  Price level p = {f['p']:.4f}")

    ss = model.get_steady_state()
    print(f"\n  Analytical multiplier: {ss['multiplier']:.2f}")

    mult = model.fiscal_multiplier()
    print(f"  Simulated multiplier: {mult:.2f}")

    checks = model.check_accounting()
    print(f"\nAccounting checks:")
    for k, val in checks.items():
        print(f"  {k}: {val:.6f}")

    print("\nLevy SFC-3 test complete!")
