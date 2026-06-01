"""
Pasinetti Price Model
=======================

Cost-push price determination from I-O matrix (dual of Leontief quantity model).
Prices are determined by costs: p = (I - A')^{-1} @ (w*l + r*k)
where k is the capital coefficient vector.

Reference: Pasinetti (1981) Structural Change and Economic Growth
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class PasinettiPrices(MacroModel):

    tradition = "IO"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Pasinetti Prices", tradition="IO",
            source_reference="Pasinetti (1981) Structural Change and Economic Growth",
            time_structure="comparative_static",
            equations=[
                ModelEquation("PP.1", r"p = (1+r)(Ap + k \cdot r) + wl", "Cost-push prices with capital", ["p","r","w"]),
                ModelEquation("PP.2", r"p|_{r=0} = (I-A)^{-1}wl", "Labour values (r=0)", ["p","w","l"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': None,
    }

    def __init__(self, A: np.ndarray, l: np.ndarray, k: np.ndarray,
                 sector_names: Optional[list] = None):
        super().__init__(name="Pasinetti Prices", description="Cost-push I-O pricing (Pasinetti 1981)")
        self.A = np.array(A, dtype=float)
        self.l = np.array(l, dtype=float)
        self.k = np.array(k, dtype=float)
        self.n = len(l)
        self.sector_names = sector_names or [f"sector_{i+1}" for i in range(self.n)]
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.sector_names:
            self.add_variable(f'p_{name}', f'Price of {name}', var_type='endogenous')

    def compute_prices(self, w: float = 1.0, r: float = 0.05) -> np.ndarray:
        I = np.eye(self.n)
        leontief_inv = np.linalg.inv(I - self.A.T)
        costs = w * self.l + r * self.k
        return leontief_inv @ costs

    def solve(self, periods: int = 50, **kwargs) -> pd.DataFrame:
        rows = []
        for r in np.linspace(0, 0.5, periods):
            p = self.compute_prices(w=1.0, r=r)
            rows.append({'r': r, 'w': 1.0, **{f'p_{n}': p[i] for i, n in enumerate(self.sector_names)}})
        self.results = pd.DataFrame(rows)
        self.results.index.name = 'point'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Pasinetti Price Model")
    print("=" * 70)
    A = np.array([[0.1, 0.2, 0.05], [0.15, 0.05, 0.1], [0.05, 0.1, 0.1]])
    l = np.array([0.5, 0.3, 0.4])
    k = np.array([2.0, 3.0, 1.5])
    m = PasinettiPrices(A, l, k, ['agriculture', 'industry', 'services'])
    p = m.compute_prices(w=1.0, r=0.05)
    print(f"Prices at w=1, r=5%: {[f'{x:.4f}' for x in p]}")
    m.solve(periods=20)
    print("Pasinetti Prices test complete!")
