"""
Sraffa Prices of Production
============================

Computes prices of production from an input-output technology matrix
following Sraffa (1960) "Production of Commodities by Means of Commodities".

Given:
    A  = n x n input-output coefficient matrix (a_ij = units of i needed per unit of j)
    l  = n-vector of direct labour coefficients
    w  = wage rate (exogenous or endogenous)
    r  = profit rate (exogenous or endogenous)

Price equation: p = (1 + r) * A' @ p + w * l

Solving for p given r:
    p = w * (I - (1 + r) * A')^{-1} @ l

The wage-profit frontier:
    w(r) = 1 / [l' @ (I - (1+r)*A')^{-1} @ e]  (normalised so p'e = 1)

Maximum profit rate R: largest r such that (1+r) is eigenvalue of A.
    R = 1/lambda_max(A) - 1
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class SraffaPrices(MacroModel):

    tradition = "Sraffian"
    OUTPUT_MAP = {
        'output': None, 'employment': None, 'inflation': None,
        'interest_rate': 'r', 'distribution': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Sraffa Prices of Production", tradition="Sraffian",
            source_reference="Sraffa (1960) Production of Commodities by Means of Commodities",
            time_structure="comparative_static",
            solution_method="matrix inversion",
            equations=[
                ModelEquation("S.1", r"p = (1+r)A^Tp + wl", "Price equation", ["p","r","w","A","l"]),
                ModelEquation("S.2", r"p = w[I-(1+r)A^T]^{-1}l", "Price solution given r", ["p","w","r"]),
                ModelEquation("S.3", r"R = 1/\lambda_{max}(A) - 1", "Maximum profit rate", ["R","A"]),
                ModelEquation("S.4", r"w(r) = 1/[l^T[I-(1+r)A^T]^{-1}e]", "Wage-profit frontier", ["w","r"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    def __init__(self, A: np.ndarray, l: np.ndarray, commodity_names: Optional[list] = None):
        super().__init__(
            name="Sraffa Prices of Production",
            description="Single-product prices of production (Sraffa 1960)"
        )
        self.A = np.array(A, dtype=float)
        self.l = np.array(l, dtype=float)
        self.n = len(l)
        self.commodity_names = commodity_names or [f"commodity_{i+1}" for i in range(self.n)]

        assert self.A.shape == (self.n, self.n), "A must be n x n"
        assert self.l.shape == (self.n,), "l must be length n"

        eigenvalues = np.linalg.eigvals(self.A)
        self.lambda_max = np.max(np.abs(eigenvalues))
        self.R_max = 1.0 / self.lambda_max - 1.0

        self.setup_model()

    def setup_model(self) -> None:
        for name in self.commodity_names:
            self.add_variable(f'p_{name}', f'Price of {name}', var_type='endogenous')
        self.add_variable('w', 'Wage rate', var_type='endogenous')

    def compute_prices(self, r: float, normalise: bool = True) -> Tuple[np.ndarray, float]:
        if r >= self.R_max:
            raise ValueError(f"r = {r:.4f} >= R_max = {self.R_max:.4f}")

        I = np.eye(self.n)
        M = I - (1 + r) * self.A.T
        M_inv = np.linalg.inv(M)

        p_unnorm = M_inv @ self.l

        if normalise:
            w = 1.0 / np.sum(p_unnorm)
            p = w * p_unnorm
        else:
            w = 1.0
            p = p_unnorm

        return p, w

    def wage_profit_frontier(self, num_points: int = 100) -> pd.DataFrame:
        r_values = np.linspace(0, self.R_max * 0.999, num_points)
        rows = []
        for r in r_values:
            p, w = self.compute_prices(r)
            rows.append({'r': r, 'w': w, **{f'p_{name}': p[i] for i, name in enumerate(self.commodity_names)}})
        return pd.DataFrame(rows)

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        r = kwargs.get('r', 0.0)
        return self.wage_profit_frontier(num_points=periods)

    def labour_values(self) -> np.ndarray:
        I = np.eye(self.n)
        return np.linalg.inv(I - self.A.T) @ self.l

    def organic_composition(self, r: float = 0.0) -> np.ndarray:
        p, w = self.compute_prices(r)
        constant_capital = self.A.T @ p
        variable_capital = w * self.l
        return constant_capital / variable_capital

    def compute_prices_with_rent(self, r: float, land: np.ndarray,
                                  land_supply: Optional[np.ndarray] = None) -> Dict:
        """K&S Ch. 10: extensive rent with heterogeneous land qualities.

        land: n-vector of land coefficients per unit output
        land_supply: if provided, determines which lands are marginal
        """
        I = np.eye(self.n)
        M = I - (1 + r) * self.A.T
        M_inv = np.linalg.inv(M)

        p_no_rent = M_inv @ self.l
        w = 1.0 / np.sum(p_no_rent)
        p = w * p_no_rent

        # Rent = residual after wages and profits on each land type
        # For extensive rent: marginal land earns zero rent
        cost_per_unit = (1 + r) * (self.A.T @ p) + w * self.l
        surplus = p - cost_per_unit
        rents = np.maximum(surplus * land, 0)

        marginal = np.argmin(np.abs(surplus)) if land_supply is None else np.argmax(land_supply)

        return {
            'prices': p, 'wage': w, 'rents': rents,
            'marginal_land': marginal, 'surplus': surplus,
        }


if __name__ == "__main__":
    print("=" * 70)
    print("Sraffa Prices of Production")
    print("=" * 70)

    # 3-commodity example: iron, wheat, pigs
    # From Sraffa-style numerical example
    A = np.array([
        [0.10, 0.20, 0.05],  # iron inputs
        [0.15, 0.05, 0.30],  # wheat inputs
        [0.05, 0.10, 0.10],  # pig inputs
    ])
    l = np.array([0.50, 0.40, 0.30])
    names = ['iron', 'wheat', 'pigs']

    model = SraffaPrices(A, l, commodity_names=names)

    print(f"\nTechnology matrix A:\n{A}")
    print(f"Labour coefficients l: {l}")
    print(f"Max eigenvalue of A: {model.lambda_max:.4f}")
    print(f"Maximum profit rate R: {model.R_max:.4f} ({model.R_max*100:.1f}%)")

    print("\n--- Prices at different profit rates ---")
    for r in [0.0, 0.10, 0.25, 0.50, model.R_max * 0.9]:
        p, w = model.compute_prices(r)
        print(f"  r = {r:.2f}: w = {w:.4f}, p = [{', '.join(f'{x:.4f}' for x in p)}]")

    print("\n--- Labour values (r=0 prices) ---")
    lv = model.labour_values()
    for i, name in enumerate(names):
        print(f"  {name}: {lv[i]:.4f}")

    print("\n--- Wage-profit frontier (10 points) ---")
    wpf = model.wage_profit_frontier(num_points=10)
    print(wpf[['r', 'w']].to_string(index=False))

    print("\n--- Organic composition of capital (r=0.10) ---")
    oc = model.organic_composition(r=0.10)
    for i, name in enumerate(names):
        print(f"  {name}: {oc[i]:.4f}")

    print("\nSraffa prices model test complete!")
