"""
K+S Baseline ABM (Dosi et al 2010)
=====================================

Simplified Keynes+Schumpeter 2-sector agent-based model.
Capital-goods firms innovate, consumption-goods firms produce,
households consume wages, bank provides credit.

This is a minimal viable version — captures the core mechanisms
(innovation, competition, credit, demand) without the full
complexity of the original.

Reference: Dosi et al (2010) JEDC
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class Firm:
    def __init__(self, firm_id: int, productivity: float, capital: float):
        self.id = firm_id
        self.productivity = productivity
        self.capital = capital
        self.output = 0.0
        self.profit = 0.0
        self.debt = 0.0
        self.market_share = 0.0
        self.price = 1.0
        self.alive = True
        self.rd_spending = 0.0

    def produce(self, demand: float):
        self.output = min(demand, self.productivity * self.capital)
        revenue = self.price * self.output
        cost = 0.8 * self.output
        interest = 0.04 * self.debt
        self.profit = revenue - cost - interest - self.rd_spending

    def innovate(self, rng, all_firms, rd_intensity: float = 0.04,
                 inn_prob: float = 0.15, imit_prob: float = 0.15,
                 inn_step: float = 0.03):
        """Dosi et al. two-step R&D: innovation then imitation."""
        self.rd_spending = rd_intensity * max(self.output * self.price, 0)

        # Step 1: Innovation (stochastic search)
        if rng.random() < inn_prob:
            draw = rng.normal(0, inn_step)
            new_prod = self.productivity * (1 + draw)
            if new_prod > self.productivity:
                self.productivity = new_prod

        # Step 2: Imitation (copy best practice from peers)
        if rng.random() < imit_prob:
            alive_prods = [f.productivity for f in all_firms if f.alive and f.id != self.id]
            if alive_prods:
                best = max(alive_prods)
                if best > self.productivity:
                    self.productivity = self.productivity + 0.5 * (best - self.productivity)

    def invest(self, rng, credit_limit: float = float('inf')):
        """Investment with credit rationing (Stiglitz-Weiss)."""
        if self.profit > 0:
            desired = 0.1 * self.profit
        else:
            desired = 0.0
        # Credit rationing: bank limits lending based on debt/capital ratio
        max_debt = 2.0 * self.capital
        available_credit = max(max_debt - self.debt, 0)
        available_credit = min(available_credit, credit_limit)
        investment = min(desired, self.profit + available_credit) if self.profit > 0 else 0
        investment = max(investment, 0)
        self.capital += investment
        if investment > self.profit:
            self.debt += investment - max(self.profit, 0)

    def update_price(self):
        unit_cost = 0.8 / max(self.productivity, 0.01)
        self.price = 1.2 * unit_cost


class KSBaseline(MacroModel):

    tradition = "ABM"
    OUTPUT_MAP = {
        'output': 'GDP', 'employment': None, 'inflation': 'avg_price',
        'interest_rate': None, 'distribution': 'herfindahl',
    }

    def __init__(self, n_firms: int = 50, seed: int = 42):
        super().__init__(name="K+S Baseline", description="Keynes+Schumpeter ABM (Dosi et al 2010)")
        self.n_firms = n_firms
        self.seed = seed
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('GDP', 'Total output'), ('unemployment', 'Unemployment rate'),
                     ('avg_productivity', 'Average productivity'),
                     ('avg_price', 'Average price level'),
                     ('n_alive', 'Number of surviving firms'),
                     ('herfindahl', 'Market concentration (HHI)')]:
            self.add_variable(n, d, var_type='endogenous')

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="K+S Baseline ABM", tradition="ABM",
            source_reference="Dosi, Fagiolo & Roventini (2010) JEDC",
            solution_method="agent-based simulation",
            equations=[
                ModelEquation("D.1", r"Pr(innovation) = p_{inn}", "Innovation draw", source="Dosi et al. Table 1"),
                ModelEquation("D.2", r"A^{new} = A(1 + \mathcal{N}(0, \sigma_{inn}))", "Innovation step", source="Dosi et al."),
                ModelEquation("D.3", r"A^{imit} = A + 0.5(A^{best} - A)", "Imitation", source="Dosi et al."),
                ModelEquation("D.4", r"I = 0.1 \cdot \max(\pi, 0)", "Investment from profits", source="simplified"),
                ModelEquation("D.5", r"p = 1.2 \cdot UC", "Cost-plus pricing", source="Dosi et al."),
                ModelEquation("D.6", r"L_{max} = 2K", "Credit rationing (Stiglitz-Weiss)", source="Dosi et al."),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'innovation', 'credit_rationing', 'markup_pricing'],
        )

    def get_steady_state(self) -> Dict[str, float]:
        if self.results is None:
            self.solve(periods=500)
        tail = self.results.iloc[-100:]
        return {col: tail[col].mean() for col in tail.columns
                if isinstance(tail[col].iloc[0], (int, float, np.integer, np.floating))}

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)

        firms = [Firm(i, rng.uniform(0.8, 1.2), rng.uniform(5, 15)) for i in range(self.n_firms)]
        total_labour = self.n_firms * 10

        rows = []
        for t in range(periods):
            alive_firms = [f for f in firms if f.alive]
            n_alive = len(alive_firms)
            if n_alive == 0:
                break

            total_capital = sum(f.capital for f in alive_firms)
            for f in alive_firms:
                f.market_share = f.capital / total_capital if total_capital > 0 else 1/n_alive

            total_demand = total_labour * 0.9  # wages = 90% of labour
            for f in alive_firms:
                f.produce(f.market_share * total_demand)
                f.update_price()

            GDP = sum(f.output for f in alive_firms)
            employed = min(GDP / 1.0, total_labour)
            unemployment = 1 - employed / total_labour

            for f in alive_firms:
                f.innovate(rng, firms)
                f.invest(rng)
                if f.capital < 0.5 or (f.profit < -5 and f.debt > 3 * f.capital):
                    f.alive = False

            if rng.random() < 0.02 and n_alive < self.n_firms:
                new_prod = np.mean([f.productivity for f in alive_firms])
                firms.append(Firm(len(firms), new_prod * rng.uniform(0.9, 1.1), 10))
                firms[-1].alive = True

            alive = [f for f in firms if f.alive]
            shares = np.array([f.market_share for f in alive])
            hhi = np.sum(shares ** 2) if len(shares) > 0 else 1.0

            rows.append({
                'GDP': GDP,
                'unemployment': max(0, unemployment),
                'avg_productivity': np.mean([f.productivity for f in alive]) if alive else 0,
                'avg_price': np.mean([f.price for f in alive]) if alive else 0,
                'n_alive': len(alive),
                'herfindahl': hhi,
                'total_debt': sum(f.debt for f in alive) if alive else 0,
                'total_rd': sum(f.rd_spending for f in alive) if alive else 0,
            })

        self.results = pd.DataFrame(rows)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("K+S Baseline ABM (Dosi et al 2010)")
    print("=" * 70)
    m = KSBaseline(n_firms=50)
    r = m.solve(periods=200)
    print(f"Final: GDP={r['GDP'].iloc[-1]:.1f}, firms={r['n_alive'].iloc[-1]:.0f}, "
          f"unemp={r['unemployment'].iloc[-1]*100:.1f}%")
    print(f"Productivity growth: {r['avg_productivity'].iloc[0]:.3f} -> {r['avg_productivity'].iloc[-1]:.3f}")
    print(f"HHI: {r['herfindahl'].iloc[-1]:.4f}")
    print("K+S Baseline test complete!")
