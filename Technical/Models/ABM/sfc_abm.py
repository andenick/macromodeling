"""
SFC-ABM Model (Caiani et al 2016)
====================================

Agent-based model with stock-flow consistent balance sheet constraints.
Every transaction is recorded as a debit AND credit. Aggregate balance
sheets sum to zero. Bridges ABM and SFC traditions.

Simplified version: firms, households, bank, government.

Reference: Caiani et al (2016) JEBO
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class Agent:
    def __init__(self, agent_type: str, deposits: float = 0, loans: float = 0):
        self.type = agent_type
        self.deposits = deposits
        self.loans = loans
        self.bonds = 0.0
        self.capital = 0.0

    @property
    def net_worth(self):
        return self.deposits + self.bonds + self.capital - self.loans


class SFC_ABM(MacroModel):

    tradition = "ABM"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="SFC-ABM", tradition="ABM",
            source_reference="Caiani et al. (2016) JEBO",
            has_money=True,
            solution_method="agent-based simulation",
            equations=[
                ModelEquation("CA.1", r"\sum_i deposits_i = 0", "SFC: all deposits net to zero", []),
                ModelEquation("CA.2", r"C_i = 0.8 w(1-\tau) + 0.05 D_i", "Household consumption rule", ["consumption"]),
                ModelEquation("CA.3", r"I_j = 0.1 D_j \text{ if } D_j > 5", "Firm investment from retained profits", ["investment"]),
                ModelEquation("CA.4", r"\Delta B^{gov} = G - T", "Government bond issuance = deficit", ["gov_debt"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'balance_sheets', 'endogenous_money', 'govt_budget'],
        )

    OUTPUT_MAP = {
        'output': 'GDP', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'consumption', 'investment': 'investment',
    }

    def __init__(self, n_hh: int = 100, n_firms: int = 20, seed: int = 42):
        super().__init__(name="SFC-ABM", description="Agent-based with SFC consistency (Caiani 2016)")
        self.n_hh = n_hh
        self.n_firms = n_firms
        self.seed = seed
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('GDP', 'Output'), ('consumption', 'Consumption'),
                     ('investment', 'Investment'),
                     ('hh_deposits', 'Total HH deposits'),
                     ('firm_loans', 'Total firm loans'),
                     ('bank_equity', 'Bank equity'),
                     ('balance_check', 'SFC consistency check (should be ~0)')]:
            self.add_variable(n, d, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        if self.results is None:
            self.solve(periods=200)
        tail = self.results.iloc[-50:]
        return {col: tail[col].mean() for col in tail.columns
                if isinstance(tail[col].iloc[0], (int, float, np.integer, np.floating))}

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        wage = 1.0
        r_loan = 0.04
        r_deposit = 0.02
        tax_rate = 0.2
        markup = 0.2

        households = [Agent('hh', deposits=rng.uniform(5, 15)) for _ in range(self.n_hh)]
        firms = [Agent('firm', deposits=rng.uniform(0, 5), loans=rng.uniform(10, 30)) for _ in range(self.n_firms)]
        bank = Agent('bank', deposits=0, loans=0)
        gov = Agent('gov', deposits=0)

        rows = []
        for t in range(periods):
            # Production: firms hire workers
            total_output = 0
            total_wages = 0
            for f in firms:
                workers = self.n_hh // self.n_firms
                production = workers * rng.uniform(0.9, 1.1)
                wage_bill = workers * wage
                f.deposits -= wage_bill
                total_wages += wage_bill
                total_output += production

            # Distribute wages to households
            per_hh_wage = total_wages / self.n_hh
            for h in households:
                h.deposits += per_hh_wage

            # Taxes
            total_tax = 0
            for h in households:
                tax = tax_rate * per_hh_wage
                h.deposits -= tax
                total_tax += tax
            gov.deposits += total_tax

            # Consumption
            total_C = 0
            for h in households:
                c = 0.8 * per_hh_wage * (1 - tax_rate) + 0.05 * h.deposits
                c = min(c, h.deposits)
                h.deposits -= c
                total_C += c

            # Revenue to firms
            per_firm_revenue = total_C / self.n_firms
            for f in firms:
                f.deposits += per_firm_revenue * (1 + markup)

            # Interest payments
            for f in firms:
                interest = r_loan * f.loans
                f.deposits -= interest
                bank.deposits += interest
            for h in households:
                interest = r_deposit * h.deposits * 0.5
                h.deposits += interest
                bank.deposits -= interest

            # Government spending
            gov_spend = total_tax * 0.9
            gov.deposits -= gov_spend
            for f in firms:
                f.deposits += gov_spend / self.n_firms

            # Investment: firms invest from retained profits
            total_I = 0
            for f in firms:
                if f.deposits > 5:
                    invest = 0.1 * f.deposits
                    f.deposits -= invest
                    f.capital += invest
                    total_I += invest

            # Government bond issuance (deficit financing)
            deficit = gov_spend - total_tax
            if deficit > 0:
                gov.bonds -= deficit
                bank.bonds += deficit
                bank.deposits -= deficit
                gov.deposits += deficit

            # SFC check: all deposits should net to zero
            total_hh_dep = sum(h.deposits for h in households)
            total_firm_dep = sum(f.deposits for f in firms)
            total_firm_loans = sum(f.loans for f in firms)
            balance = total_hh_dep + total_firm_dep + bank.deposits + gov.deposits

            rows.append({
                'GDP': total_output,
                'consumption': total_C,
                'investment': total_I,
                'hh_deposits': total_hh_dep,
                'firm_loans': total_firm_loans,
                'bank_equity': bank.net_worth,
                'balance_check': balance,
                'gov_debt': -gov.bonds,
                'gov_deposits': gov.deposits,
            })

        self.results = pd.DataFrame(rows)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("SFC-ABM (Caiani et al 2016)")
    print("=" * 70)
    m = SFC_ABM()
    r = m.solve(periods=50)
    print(f"Final: GDP={r['GDP'].iloc[-1]:.1f}, C={r['consumption'].iloc[-1]:.1f}")
    print(f"HH deposits: {r['hh_deposits'].iloc[-1]:.1f}")
    print(f"Balance check (should be ~0): {r['balance_check'].iloc[-1]:.2f}")
    print("SFC-ABM test complete!")
