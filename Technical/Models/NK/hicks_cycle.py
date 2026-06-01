"""
Hicks (1950) Multiplier-Accelerator Cycle Model
==================================================

Y_t = C_t + I_t + G
C_t = c * Y_{t-1}
I_t = v * (Y_{t-1} - Y_{t-2})
With floor and ceiling constraints to produce bounded cycles.

Reference: Hicks (1950), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class HicksCycle(MacroModel):

    tradition = "NK"

    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'investment': 'I',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Hicks Cycle",
            tradition="NK",
            source_reference="Hicks (1950) A Contribution to the Theory of the Trade Cycle",
            has_prices=False,
            has_money=False,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=False,
            solution_method="iterative",
            equations=[
                ModelEquation("H.1", r"C_t = c \cdot Y_{t-1}",
                              "Consumption lag: MPC c out of last-period income", ["C", "Y"]),
                ModelEquation("H.2", r"I_t = v(Y_{t-1} - Y_{t-2})",
                              "Accelerator investment: v times change in income", ["I", "Y"]),
                ModelEquation("H.3", r"Y_t = \max(\min(C_t + I_t + G,\ Y_{ceil}),\ Y_{floor})",
                              "GDP constrained by full-employment ceiling and depreciation floor",
                              ["Y", "C", "I"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined'],
        )

    def __init__(
        self,
        c: float = 0.7,
        v: float = 1.5,
        G: float = 100.0,
        Y_floor_ratio: float = 0.8,
        Y_ceiling_ratio: float = 1.3,
    ):
        super().__init__(
            name="Hicks Cycle",
            description="Multiplier-accelerator with floor and ceiling (Hicks 1950)"
        )
        self.set_parameter('c', c)
        self.set_parameter('v', v)
        self.set_parameter('G', G)
        self.set_parameter('Y_floor_ratio', Y_floor_ratio)
        self.set_parameter('Y_ceiling_ratio', Y_ceiling_ratio)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'Output'), ('C', 'Consumption'),
            ('I', 'Investment'), ('Y_eq', 'Equilibrium output'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        Y_eq = p['G'] / (1 - p['c'])
        C_eq = p['c'] * Y_eq
        I_eq = 0.0
        return {'Y': Y_eq, 'C': C_eq, 'I': I_eq, 'Y_eq': Y_eq}

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        c_mpc, v_acc, G = p['c'], p['v'], p['G']

        ss = self.get_steady_state()
        Y_eq = ss['Y']
        Y_floor = Y_eq * p['Y_floor_ratio']
        Y_ceiling = Y_eq * p['Y_ceiling_ratio']

        Y = np.zeros(periods)
        C = np.zeros(periods)
        I = np.zeros(periods)

        shock_period = kwargs.get('shock_period', 3)
        shock_size = kwargs.get('shock_size', 0.1)

        Y[0] = Y_eq
        Y[1] = Y_eq
        C[0] = c_mpc * Y_eq
        C[1] = c_mpc * Y_eq

        for t in range(2, periods):
            C[t] = c_mpc * Y[t - 1]
            I[t] = v_acc * (Y[t - 1] - Y[t - 2])
            if t == shock_period:
                I[t] += shock_size * Y_eq

            Y_unconstrained = C[t] + I[t] + G
            Y[t] = np.clip(Y_unconstrained, Y_floor, Y_ceiling)

        self.results = pd.DataFrame({
            'Y': Y, 'C': C, 'I': I, 'Y_eq': np.full(periods, Y_eq),
        })
        self.results.index.name = 'period'
        return self.results
