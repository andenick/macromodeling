"""
Model SIMEX - SIM with Expectations
=====================================

Godley & Lavoie (2012) Chapter 3.
Extends Model SIM by replacing the perfect-foresight consumption function
with one based on expected disposable income (adaptive expectations).

Key difference from SIM:
    SIM:   C = alpha1 * YD + alpha2 * H_h(-1)       (current YD known)
    SIMEX: C = alpha1 * YDe + alpha2 * H_h(-1)      (expected YD)
           YDe = YD(-1)                               (naive expectations)

Reference: kennt/monetary-economics Chapter 3 Model SIMEX.ipynb
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.sfc_model import SFCModel


class ModelSIMEX(SFCModel):

    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'N', 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model SIMEX", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 3 — expectations variant",
            has_expectations=True,
            equations=[
                ModelEquation("3.7E", r"C = \alpha_1 YD^e + \alpha_2 H_{h-1}", "Consumption from expected income", ["C","YDe","H_h"]),
                ModelEquation("4.16A", r"YD^e = YD_{-1}", "Adaptive expectations", ["YDe","YD"]),
                ModelEquation("3.9", r"\Delta H_h = YD - C", "Wealth from actual saving", ["H_h","YD","C"]),
                ModelEquation("4.17", r"H_h - H_d = YD - YD^e", "Money buffer", ["H_h","YD","YDe"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'govt_budget', 'forward_expectations'],
        )

    def __init__(self, alpha1=0.6, alpha2=0.4, theta=0.2, G=20.0, W=1.0):
        super().__init__(name="Model SIMEX", description="SIM with expectations (GL Ch 3)")
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('theta', theta)
        self.G_value = G
        self.W_value = W
        self._add_variables()
        self._add_equations()

    def _add_variables(self):
        for name, desc, init in [
            ('Y', 'GDP', 0), ('YD', 'Disposable income', 0),
            ('YDe', 'Expected disposable income', 0),
            ('T', 'Taxes', 0), ('C', 'Consumption', 0),
            ('H_h', 'Household wealth', 0), ('H_s', 'Government debt', 0),
            ('N', 'Employment', 0), ('G', 'Government spending', self.G_value),
        ]:
            self.add_variable(name, desc, var_type='exogenous' if name == 'G' else 'endogenous',
                            initial_value=init)

    def _add_equations(self):
        def eq_Y(t, variables, parameters, exogenous):
            return variables.loc[t, 'C'] + self.G_value

        def eq_T(t, variables, parameters, exogenous):
            return parameters['theta'] * variables.loc[t, 'Y']

        def eq_YD(t, variables, parameters, exogenous):
            return variables.loc[t, 'Y'] - variables.loc[t, 'T']

        def eq_YDe(t, variables, parameters, exogenous):
            return variables.loc[t-1, 'YD'] if t > 0 else self.G_value * (1 - parameters['theta'])

        def eq_C(t, variables, parameters, exogenous):
            H_lag = variables.loc[t-1, 'H_h'] if t > 0 else 0.0
            return parameters['alpha1'] * variables.loc[t, 'YDe'] + parameters['alpha2'] * H_lag

        def eq_H_h(t, variables, parameters, exogenous):
            H_lag = variables.loc[t-1, 'H_h'] if t > 0 else 0.0
            return H_lag + variables.loc[t, 'YD'] - variables.loc[t, 'C']

        def eq_H_s(t, variables, parameters, exogenous):
            H_lag = variables.loc[t-1, 'H_s'] if t > 0 else 0.0
            return H_lag + self.G_value - variables.loc[t, 'T']

        def eq_N(t, variables, parameters, exogenous):
            return variables.loc[t, 'Y'] / self.W_value

        for name, fn in [('Y', eq_Y), ('T', eq_T), ('YD', eq_YD), ('YDe', eq_YDe),
                         ('C', eq_C), ('H_h', eq_H_h), ('H_s', eq_H_s), ('N', eq_N)]:
            self.add_equation(name, fn)

    def get_steady_state(self) -> Dict[str, float]:
        a1, a2, theta = self.parameters['alpha1'], self.parameters['alpha2'], self.parameters['theta']
        G = self.G_value
        # In SS: YD = YDe, C = a1*YD + a2*H, YD = Y - T, T = theta*Y, Y = C + G
        # And H is constant so YD = C => a2*H = (1-a1)*YD
        # Solving: Y = G/theta * 1/(1 - (1-theta)/theta * a2*(1-a1)/(a2))
        # Simpler: from Y = C + G, C = a1*YD + a2*H, YD = (1-theta)*Y, deltaH=0 => C=YD
        # So YD = a1*YD + a2*H => H = (1-a1)*YD/a2
        # And C = YD = (1-theta)*Y => Y = G + (1-theta)*Y => Y = G/theta
        Y_ss = G / theta
        T_ss = theta * Y_ss
        YD_ss = Y_ss - T_ss
        C_ss = YD_ss  # in SS, saving = 0
        H_ss = (1 - a1) * YD_ss / a2
        return {'Y': Y_ss, 'YD': YD_ss, 'YDe': YD_ss, 'T': T_ss, 'C': C_ss,
                'H_h': H_ss, 'H_s': H_ss, 'G': G}


if __name__ == "__main__":
    print("=" * 70)
    print("Model SIMEX — SIM with Expectations (GL Chapter 3)")
    print("=" * 70)

    model = ModelSIMEX()
    ss = model.get_steady_state()
    print(f"\nAnalytical steady state: Y={ss['Y']:.2f}, C={ss['C']:.2f}, H={ss['H_h']:.2f}")

    from framework.solver import simulate_model
    results = simulate_model(model, periods=100)

    final = results.iloc[-1]
    print(f"Simulation (t=99):     Y={final['Y']:.2f}, C={final['C']:.2f}, H_h={final['H_h']:.2f}")
    print(f"YD vs YDe gap (t=5):   YD={results.loc[5,'YD']:.2f}, YDe={results.loc[5,'YDe']:.2f}")
    assert abs(final['Y'] - ss['Y']) < 0.1, "Failed to converge to steady state"
    assert abs(final['H_h'] - final['H_s']) < 0.01, "Stock equilibrium violated"
    print("\nModel SIMEX test complete!")
