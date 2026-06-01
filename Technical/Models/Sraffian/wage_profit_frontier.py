"""
Wage-Profit Frontier with Choice of Technique
================================================

Standalone model for comparing multiple production techniques.
The wage-profit frontier is the outer envelope of individual technique frontiers.
Detects reswitching (Cambridge Capital Controversy).

Reference: Kurz & Salvadori (1995), Sraffa (1960)
"""

import numpy as np
import pandas as pd
from typing import List, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class WageProfitFrontier(MacroModel):

    tradition = "Sraffian"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Wage-Profit Frontier", tradition="Sraffian",
            source_reference="Kurz & Salvadori (1995) Ch. 5",
            time_structure="comparative_static",
            equations=[
                ModelEquation("WPF.1", r"w^{(k)}(r) = 1/[l^{(k)T}(I-(1+r)A^{(k)T})^{-1}e]", "Frontier for technique k", ["w","r"]),
                ModelEquation("WPF.2", r"w^*(r) = \max_k w^{(k)}(r)", "Outer envelope = cost-minimizing technique", ["w"]),
                ModelEquation("WPF.3", r"\text{Switch point: } w^{(j)}(r_s) = w^{(k)}(r_s)", "Technique switch", ["r"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': 'w',
    }

    def __init__(self, techniques: List[dict]):
        """Each technique: {'A': ndarray, 'l': ndarray, 'name': str}"""
        super().__init__(name="Wage-Profit Frontier",
                         description="Choice of technique with reswitching (Kurz-Salvadori)")
        self.techniques = techniques
        self.setup_model()

    def setup_model(self) -> None:
        self.add_variable('r', 'Profit rate', var_type='endogenous')
        self.add_variable('w', 'Wage rate', var_type='endogenous')
        self.add_variable('technique', 'Optimal technique index', var_type='endogenous')

    def _frontier_for_technique(self, tech: dict, r_values: np.ndarray) -> np.ndarray:
        A, l = tech['A'], tech['l']
        n = len(l)
        I = np.eye(n)
        wages = np.full(len(r_values), np.nan)
        for i, r in enumerate(r_values):
            try:
                M = I - (1 + r) * A.T
                p_unnorm = np.linalg.solve(M, l)
                if np.all(p_unnorm > 0):
                    wages[i] = 1.0 / np.sum(p_unnorm)
            except np.linalg.LinAlgError:
                pass
        return wages

    def solve(self, periods: int = 500, **kwargs) -> pd.DataFrame:
        r_max = kwargs.get('r_max', 1.5)
        r_values = np.linspace(0, r_max, periods)
        all_wages = []
        for tech in self.techniques:
            all_wages.append(self._frontier_for_technique(tech, r_values))

        best_w = np.full(periods, -1.0)
        best_tech = np.full(periods, -1, dtype=int)
        for i in range(periods):
            for j, wages in enumerate(all_wages):
                if not np.isnan(wages[i]) and wages[i] > best_w[i]:
                    best_w[i] = wages[i]
                    best_tech[i] = j

        data = {'r': r_values, 'w': best_w, 'technique': best_tech}
        for j, tech in enumerate(self.techniques):
            data[f'w_{tech.get("name", j)}'] = all_wages[j]
        self.results = pd.DataFrame(data)
        self.results.index.name = 'point'
        return self.results

    def count_switches(self) -> int:
        if self.results is None:
            self.solve()
        valid = self.results[self.results['technique'] >= 0]['technique']
        return int(valid.diff().ne(0).sum()) - 1

    def reswitching_detected(self) -> bool:
        if self.results is None:
            self.solve()
        valid = self.results[self.results['technique'] >= 0]['technique']
        seen = set()
        returned = False
        prev = None
        for t in valid:
            if t != prev:
                if t in seen:
                    returned = True
                    break
                seen.add(t)
                prev = t
        return returned


if __name__ == "__main__":
    print("=" * 70)
    print("Wage-Profit Frontier with Choice of Technique")
    print("=" * 70)

    techs = [
        {'A': np.array([[0.3, 0.1], [0.1, 0.2]]), 'l': np.array([0.5, 0.5]), 'name': 'alpha'},
        {'A': np.array([[0.1, 0.3], [0.2, 0.1]]), 'l': np.array([0.6, 0.3]), 'name': 'beta'},
    ]
    m = WageProfitFrontier(techs)
    r = m.solve(periods=500, r_max=1.0)
    print(f"Switches: {m.count_switches()}")
    print(f"Reswitching detected: {m.reswitching_detected()}")
    valid = r[r['technique'] >= 0]
    print(f"Frontier range: r=[{valid['r'].min():.3f}, {valid['r'].max():.3f}]")
    print("Wage-Profit Frontier test complete!")
