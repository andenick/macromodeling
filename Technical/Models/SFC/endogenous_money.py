"""
Post-Keynesian Endogenous Money Model
=======================================

Horizontalist model: money supply is endogenous, driven by credit demand.
Bank loans create deposits. Central bank sets interest rate, not money supply.

Equations:
    Y = C + I
    C = alpha1 * YD + alpha2 * V_{-1}
    YD = Y - T
    T = theta * Y
    I = I0 + gamma * Y - delta_i * r_L
    L = L_{-1} + Delta_L    (loans = investment financing)
    M = L                    (loans create deposits)
    r_L = r_cb + markup_bank

Key insight: M tracks L — money supply follows demand, not vice versa.

Reference: Lavoie (2014) Ch. 4, DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class EndogenousMoney(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': 'r_L', 'distribution': None,
        'consumption': 'C', 'investment': 'I',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Endogenous Money", tradition="SFC",
            source_reference="Lavoie (2014) Ch. 4, Horizontalism",
            has_money=True,
            equations=[
                ModelEquation("EM.1", r"Y = C + I", "GDP identity", ["Y","C","I"]),
                ModelEquation("EM.2", r"C = \alpha_1 YD + \alpha_2 V_{-1}", "Consumption", ["C","YD","V"]),
                ModelEquation("EM.3", r"I = I_0 + \gamma Y - \delta_i r_L", "Investment", ["I","Y"]),
                ModelEquation("EM.4", r"\Delta L = I", "Loans create deposits", ["L","I"]),
                ModelEquation("EM.5", r"M = L", "Money supply = loans", ["M","L"]),
                ModelEquation("EM.6", r"r_L = r_{cb} + markup", "Lending rate", ["r_L"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'endogenous_money', 'balance_sheets', 'govt_budget'],
        )

    def __init__(
        self,
        r_cb: float = 0.03,
        markup_bank: float = 0.02,
        alpha1: float = 0.8,
        alpha2: float = 0.1,
        gamma: float = 0.15,
        delta_i: float = 5.0,
        theta: float = 0.2,
        I0: float = 20.0,
    ):
        super().__init__(
            name="Endogenous Money",
            description="Horizontalist credit-money model (Lavoie 2014)"
        )
        self.set_parameter('r_cb', r_cb)
        self.set_parameter('markup_bank', markup_bank)
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('gamma', gamma)
        self.set_parameter('delta_i', delta_i)
        self.set_parameter('theta', theta)
        self.set_parameter('I0', I0)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'Output'), ('C', 'Consumption'), ('I', 'Investment'),
            ('YD', 'Disposable income'), ('T', 'Taxes'),
            ('V', 'Household wealth'), ('L', 'Bank loans'),
            ('M', 'Money supply (deposits)'), ('r_L', 'Lending rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        r_L = p['r_cb'] + p['markup_bank']

        Y = np.zeros(periods)
        C = np.zeros(periods)
        I = np.zeros(periods)
        YD = np.zeros(periods)
        T = np.zeros(periods)
        V = np.zeros(periods)
        L = np.zeros(periods)
        M = np.zeros(periods)

        Y[0] = kwargs.get('Y0', 100.0)
        V[0] = kwargs.get('V0', 50.0)

        for t in range(periods):
            for _ in range(80):
                I[t] = p['I0'] + p['gamma'] * Y[t] - p['delta_i'] * r_L
                I[t] = max(I[t], 0)
                T[t] = p['theta'] * Y[t]
                YD[t] = Y[t] - T[t]
                V_prev = V[t - 1] if t > 0 else V[0]
                C[t] = p['alpha1'] * YD[t] + p['alpha2'] * V_prev
                Y[t] = C[t] + I[t]

            T[t] = p['theta'] * Y[t]
            YD[t] = Y[t] - T[t]
            if t < periods - 1:
                V[t + 1] = V[t] + YD[t] - C[t]

            L_prev = L[t - 1] if t > 0 else 0
            L[t] = L_prev + I[t]
            M[t] = L[t]

        self.results = pd.DataFrame({
            'Y': Y, 'C': C, 'I': I, 'YD': YD, 'T': T,
            'V': V, 'L': L, 'M': M, 'r_L': np.full(periods, r_L),
        })
        self.results.index.name = 'period'
        return self.results
