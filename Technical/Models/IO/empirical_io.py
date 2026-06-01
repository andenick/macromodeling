"""
Empirical Input-Output Model
===============================

Data-driven I-O model using real-world input-output tables.
Computes Leontief inverse, output multipliers, employment multipliers.
Can compare theoretical prices (pasinetti_prices.py) with empirical I-O prices.

Uses bundled example data or iopy for OECD/EXIOBASE tables.

Reference: Leontief (1986), Miller & Blair (2009)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class EmpiricalIO(MacroModel):

    tradition = "IO"
    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Empirical I-O", tradition="IO",
            source_reference="Miller & Blair (2009); Leontief (1986)",
            time_structure="comparative_static",
            solution_method="matrix inversion",
            equations=[
                ModelEquation("IO.1", r"x = Ax + f", "Input-output balance", ["x","A","f"]),
                ModelEquation("IO.2", r"x = (I-A)^{-1}f = Lf", "Leontief solution", ["x","L","f"]),
                ModelEquation("IO.3", r"m_j = \mathbf{1}'L_j", "Output multiplier for sector j", ["m"]),
                ModelEquation("IO.4", r"e_j = l'L_j", "Employment multiplier", ["e","l"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    def __init__(
        self,
        A: Optional[np.ndarray] = None,
        sector_names: Optional[list] = None,
        final_demand: Optional[np.ndarray] = None,
        labour_coefficients: Optional[np.ndarray] = None,
    ):
        super().__init__(
            name="Empirical I-O",
            description="Data-driven Leontief model with multiplier analysis"
        )
        if A is None:
            # 5-sector stylised US economy
            self._A = np.array([
                [0.10, 0.15, 0.05, 0.02, 0.01],
                [0.20, 0.10, 0.10, 0.05, 0.03],
                [0.05, 0.08, 0.15, 0.10, 0.05],
                [0.03, 0.05, 0.08, 0.10, 0.15],
                [0.02, 0.03, 0.05, 0.08, 0.10],
            ])
            self._sector_names = ['Agriculture', 'Manufacturing', 'Services', 'Finance', 'Government']
            self._final_demand = np.array([20, 50, 80, 40, 30])
            self._labour = np.array([0.30, 0.20, 0.35, 0.15, 0.40])
        else:
            self._A = A
            self._sector_names = sector_names or [f'Sector_{i}' for i in range(len(A))]
            self._final_demand = final_demand if final_demand is not None else np.ones(len(A)) * 10
            self._labour = labour_coefficients if labour_coefficients is not None else np.ones(len(A)) * 0.3

        self.n_sectors = len(self._A)
        self.setup_model()

    def setup_model(self) -> None:
        self.add_variable('X', 'Gross output vector', var_type='endogenous')
        self.add_variable('L', 'Leontief inverse', var_type='endogenous')

    def leontief_inverse(self) -> np.ndarray:
        I = np.eye(self.n_sectors)
        return np.linalg.inv(I - self._A)

    def output_multipliers(self) -> np.ndarray:
        L = self.leontief_inverse()
        return L.sum(axis=0)

    def employment_multipliers(self) -> np.ndarray:
        L = self.leontief_inverse()
        return self._labour @ L

    def solve(self, periods: int = 1, **kwargs) -> pd.DataFrame:
        L = self.leontief_inverse()
        fd = kwargs.get('final_demand', self._final_demand)
        X = L @ fd

        out_mult = self.output_multipliers()
        emp_mult = self.employment_multipliers()
        total_employment = self._labour @ X

        self._L = L
        self._X = X

        self.results = pd.DataFrame({
            'sector': self._sector_names,
            'gross_output': X,
            'final_demand': fd,
            'output_multiplier': out_mult,
            'employment_multiplier': emp_mult,
            'direct_labour': self._labour,
        })
        self.results.index.name = 'sector_id'
        return self.results

    def compare_with_pasinetti(self, w: float = 1.0, r: float = 0.05) -> pd.DataFrame:
        L_inv = self.leontief_inverse()
        # Labour value prices (r=0)
        labour_values = self._labour @ L_inv
        # Cost prices with profit
        I = np.eye(self.n_sectors)
        try:
            price_matrix = np.linalg.inv(I - (1 + r) * self._A)
            cost_prices = w * self._labour @ price_matrix
        except np.linalg.LinAlgError:
            cost_prices = labour_values * (1 + r)

        return pd.DataFrame({
            'sector': self._sector_names,
            'labour_values': labour_values,
            'cost_prices_r': cost_prices,
            'price_ratio': cost_prices / (labour_values + 1e-10),
        })
