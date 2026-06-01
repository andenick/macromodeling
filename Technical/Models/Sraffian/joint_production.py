"""
Sraffa Joint Production Model
================================

Sraffa (1960) Part II. Generalises single-product prices of production
to joint production where each process may produce multiple outputs.

Price equation: B' @ p = (1+r) * A' @ p + w * l
where B is the output matrix (not identity), A is the input matrix.

Includes reswitching detection: a technique can be optimal at low r,
not at medium r, and again at high r.

Reference: Sraffa (1960), Kurz & Salvadori (1995)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class JointProduction(MacroModel):

    tradition = "Sraffian"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Joint Production", tradition="Sraffian",
            source_reference="Sraffa (1960) Part II; Kurz & Salvadori (1995) Ch. 8",
            time_structure="comparative_static",
            solution_method="matrix inversion (non-square systems)",
            equations=[
                ModelEquation("JP.1", r"Bp = (1+r)Ap + wl", "Joint production price equation (B != I)", ["p","r","w"]),
                ModelEquation("JP.2", r"p = w[B-(1+r)A]^{-1}l", "Price solution (requires B invertible)", ["p","w"]),
                ModelEquation("JP.3", r"R = 1/\lambda_{max}(B^{-1}A) - 1", "Max profit rate", ["R"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': 'r',
        'distribution': 'w',
    }

    def __init__(self, A: np.ndarray, B: np.ndarray, l: np.ndarray,
                 commodity_names: Optional[list] = None):
        super().__init__(name="Joint Production", description="Sraffa Part II joint production")
        self.A = np.array(A, dtype=float)
        self.B = np.array(B, dtype=float)
        self.l = np.array(l, dtype=float)
        self.n = self.B.shape[1]
        self.commodity_names = commodity_names or [f"c{i+1}" for i in range(self.n)]
        self.setup_model()

    def setup_model(self) -> None:
        for name in self.commodity_names:
            self.add_variable(f'p_{name}', f'Price of {name}', var_type='endogenous')

    def compute_prices(self, r: float) -> Tuple[np.ndarray, float]:
        M = self.B.T - (1 + r) * self.A.T
        try:
            p_unnorm = np.linalg.solve(M, self.l)
        except np.linalg.LinAlgError:
            return np.full(self.n, np.nan), np.nan
        w = 1.0 / np.sum(p_unnorm)
        p = w * p_unnorm
        return p, w

    def wage_profit_frontier(self, num_points: int = 100, r_max: float = 1.0) -> pd.DataFrame:
        rows = []
        for r in np.linspace(0, r_max, num_points):
            p, w = self.compute_prices(r)
            if not np.any(np.isnan(p)) and w > 0 and np.all(p > 0):
                rows.append({'r': r, 'w': w, **{f'p_{n}': p[i] for i, n in enumerate(self.commodity_names)}})
        return pd.DataFrame(rows)

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        return self.wage_profit_frontier(num_points=periods)

    @staticmethod
    def detect_reswitching(techniques: List['JointProduction'], r_range: np.ndarray) -> pd.DataFrame:
        rows = []
        for r in r_range:
            wages = []
            for i, tech in enumerate(techniques):
                _, w = tech.compute_prices(r)
                wages.append(w if not np.isnan(w) and w > 0 else -1)
            best = int(np.argmax(wages))
            rows.append({'r': r, 'best_technique': best, 'w': max(wages)})
        df = pd.DataFrame(rows)
        switches = df['best_technique'].diff().ne(0).sum() - 1
        return df, switches


if __name__ == "__main__":
    print("=" * 70)
    print("Joint Production (Sraffa Part II)")
    print("=" * 70)

    A = np.array([[0.1, 0.2], [0.3, 0.1]])
    B = np.eye(2)
    l = np.array([0.5, 0.4])
    m = JointProduction(A, B, l, ['iron', 'wheat'])
    p, w = m.compute_prices(0.1)
    print(f"Single product (r=0.1): p={p}, w={w:.4f}")

    B_joint = np.array([[1.0, 0.1], [0.1, 1.0]])
    m2 = JointProduction(A, B_joint, l, ['iron', 'wheat'])
    p2, w2 = m2.compute_prices(0.1)
    print(f"Joint product (r=0.1): p={p2}, w={w2:.4f}")

    print("\n--- Reswitching example ---")
    A1 = np.array([[0.3, 0.1], [0.1, 0.2]])
    A2 = np.array([[0.1, 0.3], [0.2, 0.1]])
    l1, l2 = np.array([0.5, 0.5]), np.array([0.6, 0.3])
    t1 = JointProduction(A1, np.eye(2), l1)
    t2 = JointProduction(A2, np.eye(2), l2)
    df, n_switches = JointProduction.detect_reswitching([t1, t2], np.linspace(0, 0.8, 200))
    print(f"Number of technique switches: {n_switches}")
    print("Joint Production test complete!")
