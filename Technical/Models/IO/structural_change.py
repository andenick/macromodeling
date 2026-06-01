"""
Structural Change Model (Pasinetti 1981)
==========================================

Multi-sector growth with differential productivity growth rates and
income-elastic demand (Engel curves). Structural change emerges as
labour shifts from high-productivity-growth sectors to services.

Reference: Pasinetti (1981) Structural Change and Economic Growth
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class StructuralChange(MacroModel):

    tradition = "IO"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Structural Change", tradition="IO",
            source_reference="Pasinetti (1981) Ch. 4; Engel's Law",
            equations=[
                ModelEquation("SC.1", r"d_i(y) = a_i + b_i y + c_i y^2", "Demand as function of income (Engel curves)", ["d","y"]),
                ModelEquation("SC.2", r"L_i = d_i / \pi_i", "Sectoral employment = demand / productivity", ["L","d"]),
                ModelEquation("SC.3", r"\pi_{i,t} = \pi_{i,0}(1+g_i)^t", "Sector-specific productivity growth", ["pi"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined', 'demand_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': 'L_services',
        'inflation': None,
        'interest_rate': None,
        'distribution': None,
    }

    def __init__(self, n_sectors: int = 3,
                 productivity_growth: Optional[np.ndarray] = None,
                 income_elasticities: Optional[np.ndarray] = None,
                 sector_names: Optional[list] = None):
        super().__init__(name="Structural Change",
                         description="Multi-sector growth (Pasinetti 1981)")
        self.n = n_sectors
        self.sector_names = sector_names or ['agriculture', 'industry', 'services'][:n_sectors]
        self.prod_growth = productivity_growth if productivity_growth is not None else np.array([0.03, 0.02, 0.01])[:n_sectors]
        self.income_elast = income_elasticities if income_elasticities is not None else np.array([0.3, 0.8, 1.5])[:n_sectors]
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.sector_names:
            self.add_variable(f'L_{name}', f'Labour share {name}', var_type='endogenous')
            self.add_variable(f'Y_{name}', f'Output share {name}', var_type='endogenous')

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        income_growth = kwargs.get('income_growth', 0.02)
        L = np.zeros((periods, self.n))
        Y = np.zeros((periods, self.n))
        prod = np.zeros((periods, self.n))
        demand = np.zeros((periods, self.n))

        prod[0] = np.ones(self.n)
        demand[0] = np.ones(self.n) / self.n
        L[0] = demand[0] / prod[0]
        L[0] = L[0] / L[0].sum()

        for t in range(1, periods):
            prod[t] = prod[t-1] * (1 + self.prod_growth)
            income_level = (1 + income_growth) ** t
            for i in range(self.n):
                demand[t, i] = demand[0, i] * income_level ** self.income_elast[i]
            demand[t] = demand[t] / demand[t].sum()
            L[t] = demand[t] / prod[t]
            L[t] = L[t] / L[t].sum()
            Y[t] = demand[t]

        data = {}
        for i, name in enumerate(self.sector_names):
            data[f'L_{name}'] = L[:, i]
            data[f'Y_{name}'] = Y[:, i]
        self.results = pd.DataFrame(data)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Structural Change (Pasinetti 1981)")
    print("=" * 70)
    m = StructuralChange()
    r = m.solve(periods=100)
    print(f"Initial labour shares: Ag={r['L_agriculture'].iloc[0]:.3f}, Ind={r['L_industry'].iloc[0]:.3f}, Serv={r['L_services'].iloc[0]:.3f}")
    print(f"Final labour shares:   Ag={r['L_agriculture'].iloc[-1]:.3f}, Ind={r['L_industry'].iloc[-1]:.3f}, Serv={r['L_services'].iloc[-1]:.3f}")
    print("Structural Change test complete!")
