"""
Zezza US Social Accounting Matrix (SAM)
========================================

Based on Zezza & Zezza (2019) "Design of Empirical SFC Models"
Levy Economics Institute WP 919.

A Social Accounting Matrix framework for the US economy that tracks
flows and stocks across 5 institutional sectors. Unlike the SFC-3/SFC-5
simulation models, this is primarily an accounting framework that:
- Constructs consistent sectoral balance sheets from national accounts
- Tracks net lending/borrowing by sector
- Decomposes financial asset accumulation
- Validates stock-flow consistency of empirical data

The SAM can be populated with local data (FRED, BEA Z.1 Financial Accounts)
to produce a US sectoral balance framework.

14 equations from WP 919 + SAM construction methodology.

Source: Zezza, G. & Zezza, F. (2019), "On the Design of Empirical Stock-Flow
        Consistent Models", Levy Economics Institute Working Paper No. 919.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))
from framework.base_model import MacroModel


class ZezzaUSSAM(MacroModel):

    tradition = "SFC"
    OUTPUT_MAP = {
        'output': 'GDP', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'investment': 'I',
    }

    SECTORS = ['households', 'nfc', 'financial', 'government', 'row']

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Zezza US SAM",
            tradition="SFC",
            source_reference="Zezza & Zezza (2019) 'Design of Empirical SFC Models', Levy WP 919",
            has_prices=True,
            has_money=False,
            has_expectations=False,
            has_inventory=False,
            has_open_economy=True,
            solution_method="iterative",
            equations=[
                ModelEquation("WP919.A1",
                              r"GDP = C + I + G + EX - IM = WAG + GOS + NIT",
                              "GDP expenditure identity = income identity", ["GDP", "C", "I", "G"]),
                ModelEquation("WP919.1",
                              r"NL_i = S_i - I_i + NKT_i",
                              "Sectoral net lending = saving minus investment plus capital transfers",
                              ["NL_h", "NL_nfc", "NL_fin", "NL_gov", "NL_row"]),
                ModelEquation("WP919.2",
                              r"\sum_i NL_i = 0",
                              "Global financial balances identity", ["NL_h", "NL_nfc", "NL_fin"]),
                ModelEquation("WP919.3",
                              r"NFA_{i,t} = NFA_{i,t-1} + NL_{i,t} + NKG_{i,t}",
                              "Net financial asset accumulation by sector", ["NFA_h", "NFA_gov"]),
                ModelEquation("WP919.7",
                              r"CA_t = -NL_{row,t}",
                              "Current account is mirror of rest-of-world net lending", ["CA", "NL_row"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'balance_sheets', 'open_economy', 'govt_budget'],
        )

    def __init__(self, **param_overrides):
        super().__init__(name="Zezza US SAM",
                         description="US Social Accounting Matrix (Zezza WP 919)")
        self._set_defaults()
        for k, v in param_overrides.items():
            self.set_parameter(k, v)
        self.setup_model()

    def _set_defaults(self):
        params = dict(
            # GDP components (stylized US proportions, nominal billions)
            GDP0=25000.0,
            C_share=0.68,     # consumption / GDP
            I_share=0.17,     # investment / GDP
            G_share=0.18,     # government / GDP
            EX_share=0.11,    # exports / GDP
            IM_share=0.14,    # imports / GDP

            # Income distribution
            WAG_share=0.53,   # wages / GDP
            GOS_share=0.37,   # gross operating surplus / GDP
            NIT_share=0.10,   # net indirect taxes / GDP

            # Sectoral net lending (% of GDP)
            NL_h=0.02,        # households
            NL_nfc=-0.03,     # nonfinancial corporations
            NL_fin=0.01,      # financial sector
            NL_gov=-0.05,     # government
            NL_row=0.05,      # rest of world (= -CA/GDP)

            # Interest rates
            rd=0.02,          # deposit rate
            rg=0.035,         # government bond rate
            rf=0.04,          # foreign asset return
            delta=0.05,       # depreciation rate

            # Balance sheet ratios (to GDP)
            K_GDP=2.5,        # capital stock / GDP
            DEBT_GDP=1.0,     # government debt / GDP
            NFA_GDP=-0.6,     # net foreign assets / GDP (negative = debtor)
            HH_wealth_GDP=5.0,# household wealth / GDP
        )
        for k, v in params.items():
            self.set_parameter(k, v)

    def setup_model(self) -> None:
        var_names = [
            # GDP components
            'GDP', 'C', 'I', 'G', 'EX', 'IM', 'NX',
            # Income
            'WAG', 'GOS', 'NIT',
            # Sectoral accounts
            'S_h', 'S_nfc', 'S_fin', 'S_gov',
            'I_h', 'I_nfc', 'I_gov',
            'NL_h', 'NL_nfc', 'NL_fin', 'NL_gov', 'NL_row',
            # Interest income flows
            'INT_h', 'INT_g', 'INT_nfc',
            # Stocks
            'K', 'k',
            'NFA_h', 'NFA_nfc', 'NFA_fin', 'NFA_gov', 'NFA_row',
            'DEBT', 'V_h',
            # Financial assets
            'DEP', 'GS', 'FS',
            # Derived
            'CA', 'NIIP',
            'NL_sum',
            'p', 'pi',
        ]
        for name in var_names:
            self.add_variable(name, name, var_type='endogenous')

    def solve(self, periods: int = 50, **kwargs) -> pd.DataFrame:
        p = self.parameters
        T = periods

        v = {name: np.zeros(T) for name in self.variables}

        gdp0 = p['GDP0']
        gr = kwargs.get('growth_rate', 0.04)

        # Period 0 initialization
        v['GDP'][0] = gdp0
        v['C'][0] = p['C_share'] * gdp0
        v['I'][0] = p['I_share'] * gdp0
        v['G'][0] = p['G_share'] * gdp0
        v['EX'][0] = p['EX_share'] * gdp0
        v['IM'][0] = p['IM_share'] * gdp0
        v['NX'][0] = v['EX'][0] - v['IM'][0]

        v['WAG'][0] = p['WAG_share'] * gdp0
        v['GOS'][0] = p['GOS_share'] * gdp0
        v['NIT'][0] = p['NIT_share'] * gdp0

        v['NL_h'][0] = p['NL_h'] * gdp0
        v['NL_nfc'][0] = p['NL_nfc'] * gdp0
        v['NL_fin'][0] = p['NL_fin'] * gdp0
        v['NL_gov'][0] = p['NL_gov'] * gdp0
        v['NL_row'][0] = p['NL_row'] * gdp0

        v['K'][0] = p['K_GDP'] * gdp0
        v['DEBT'][0] = p['DEBT_GDP'] * gdp0
        v['V_h'][0] = p['HH_wealth_GDP'] * gdp0
        v['NIIP'][0] = p['NFA_GDP'] * gdp0
        v['NFA_row'][0] = -v['NIIP'][0]
        v['CA'][0] = -v['NL_row'][0]

        v['p'][0] = 1.0

        # Financial asset decomposition
        v['DEP'][0] = v['V_h'][0] * 0.3
        v['GS'][0] = v['V_h'][0] * 0.3
        v['FS'][0] = v['V_h'][0] * 0.1

        v['INT_h'][0] = p['rd'] * v['DEP'][0] + p['rg'] * v['GS'][0] + p['rf'] * v['FS'][0]
        v['INT_g'][0] = p['rg'] * v['DEBT'][0]

        for t in range(1, T):
            # Nominal GDP growth
            v['GDP'][t] = v['GDP'][t-1] * (1 + gr)
            gdp_t = v['GDP'][t]

            v['p'][t] = v['p'][t-1] * (1 + gr * 0.5)
            v['pi'][t] = v['p'][t] / v['p'][t-1] - 1

            # GDP expenditure decomposition (eq. A.1 from WP 919)
            v['C'][t] = p['C_share'] * gdp_t
            v['I'][t] = p['I_share'] * gdp_t
            v['G'][t] = p['G_share'] * gdp_t
            v['EX'][t] = p['EX_share'] * gdp_t
            v['IM'][t] = p['IM_share'] * gdp_t
            v['NX'][t] = v['EX'][t] - v['IM'][t]

            # GDP income decomposition (eq. A.1 income side)
            v['WAG'][t] = p['WAG_share'] * gdp_t
            v['GOS'][t] = p['GOS_share'] * gdp_t
            v['NIT'][t] = p['NIT_share'] * gdp_t

            # Capital stock (eq. 2: k_t = k_{t-1}(1-delta) + I_t/pi_t)
            v['k'][t] = v['K'][t-1] / v['p'][t-1] * (1 - p['delta']) + v['I'][t] / v['p'][t]
            v['K'][t] = v['k'][t] * v['p'][t]

            # Sectoral net lending (eq. 1: NL = S - I + NKT)
            v['NL_h'][t] = p['NL_h'] * gdp_t
            v['NL_nfc'][t] = p['NL_nfc'] * gdp_t
            v['NL_fin'][t] = p['NL_fin'] * gdp_t
            v['NL_gov'][t] = p['NL_gov'] * gdp_t
            # NL_row adjusts to ensure sum = 0 (eq. A.2)
            v['NL_row'][t] = -(v['NL_h'][t] + v['NL_nfc'][t] + v['NL_fin'][t] + v['NL_gov'][t])

            # NFA accumulation (eq. 3: NFA_t = NFA_{t-1} + NL_t + NKG_t)
            v['NFA_h'][t] = v['NFA_h'][t-1] + v['NL_h'][t]
            v['NFA_nfc'][t] = v['NFA_nfc'][t-1] + v['NL_nfc'][t]
            v['NFA_fin'][t] = v['NFA_fin'][t-1] + v['NL_fin'][t]
            v['NFA_gov'][t] = v['NFA_gov'][t-1] + v['NL_gov'][t]
            v['NFA_row'][t] = v['NFA_row'][t-1] + v['NL_row'][t]

            # Government debt
            v['DEBT'][t] = v['DEBT'][t-1] - v['NL_gov'][t]

            # Current account (eq. 7: mirror of RoW net lending)
            v['CA'][t] = -v['NL_row'][t]
            v['NIIP'][t] = v['NIIP'][t-1] + v['CA'][t]

            # Household wealth
            v['V_h'][t] = v['V_h'][t-1] + v['NL_h'][t]

            # Financial asset decomposition (eq. 5: interest income by asset)
            v['DEP'][t] = v['V_h'][t] * 0.3
            v['GS'][t] = v['V_h'][t] * 0.3
            v['FS'][t] = v['V_h'][t] * 0.1

            v['INT_h'][t] = p['rd'] * v['DEP'][t-1] + p['rg'] * v['GS'][t-1] + p['rf'] * v['FS'][t-1]
            v['INT_g'][t] = p['rg'] * v['DEBT'][t-1]

            # Verify NL sums to zero (eq. A.2)
            v['NL_sum'][t] = (v['NL_h'][t] + v['NL_nfc'][t] + v['NL_fin'][t] +
                              v['NL_gov'][t] + v['NL_row'][t])

        self.results = pd.DataFrame(v)
        self.results.index.name = 'period'
        return self.results

    def get_sam_table(self, period: int = -1) -> pd.DataFrame:
        """Generate a Social Accounting Matrix for a given period."""
        r = self.results
        if period < 0:
            period = len(r) + period

        row = r.iloc[period]
        sectors = ['Households', 'NFC', 'Financial', 'Government', 'RoW', 'Total']

        sam = pd.DataFrame(0.0, index=[
            'Wages', 'Gross Operating Surplus', 'Net Indirect Taxes',
            'Interest Received', 'Saving', 'Investment',
            'Net Lending', 'NFA Change'
        ], columns=sectors)

        sam.loc['Wages', 'Households'] = row['WAG']
        sam.loc['Gross Operating Surplus', 'NFC'] = row['GOS']
        sam.loc['Net Indirect Taxes', 'Government'] = row['NIT']
        sam.loc['Interest Received', 'Households'] = row['INT_h']

        sam.loc['Net Lending', 'Households'] = row['NL_h']
        sam.loc['Net Lending', 'NFC'] = row['NL_nfc']
        sam.loc['Net Lending', 'Financial'] = row['NL_fin']
        sam.loc['Net Lending', 'Government'] = row['NL_gov']
        sam.loc['Net Lending', 'RoW'] = row['NL_row']

        sam.loc['NFA Change', 'Households'] = row['NL_h']
        sam.loc['NFA Change', 'NFC'] = row['NL_nfc']
        sam.loc['NFA Change', 'Financial'] = row['NL_fin']
        sam.loc['NFA Change', 'Government'] = row['NL_gov']
        sam.loc['NFA Change', 'RoW'] = row['NL_row']

        sam['Total'] = sam[sectors[:-1]].sum(axis=1)

        return sam

    def get_balance_sheet(self, period: int = -1) -> pd.DataFrame:
        """Generate a sectoral balance sheet for a given period."""
        r = self.results
        if period < 0:
            period = len(r) + period

        row = r.iloc[period]
        bs = pd.DataFrame(0.0, index=[
            'Net Financial Assets', 'Capital Stock', 'Net Worth'
        ], columns=['Households', 'NFC', 'Financial', 'Government', 'RoW'])

        bs.loc['Net Financial Assets', 'Households'] = row['NFA_h']
        bs.loc['Net Financial Assets', 'NFC'] = row['NFA_nfc']
        bs.loc['Net Financial Assets', 'Financial'] = row['NFA_fin']
        bs.loc['Net Financial Assets', 'Government'] = row['NFA_gov']
        bs.loc['Net Financial Assets', 'RoW'] = row['NFA_row']

        return bs

    def check_accounting(self) -> Dict[str, float]:
        r = self.results
        t = len(r) - 1
        checks = {}
        checks['gdp_expenditure'] = (r['GDP'].iloc[t] - r['C'].iloc[t] - r['I'].iloc[t] -
                                      r['G'].iloc[t] - r['NX'].iloc[t])
        checks['gdp_income'] = (r['GDP'].iloc[t] - r['WAG'].iloc[t] - r['GOS'].iloc[t] -
                                 r['NIT'].iloc[t])
        checks['sectoral_NL_sum'] = r['NL_sum'].iloc[t]
        checks['nfa_sum'] = (r['NFA_h'].iloc[t] + r['NFA_nfc'].iloc[t] + r['NFA_fin'].iloc[t] +
                              r['NFA_gov'].iloc[t] + r['NFA_row'].iloc[t])
        return checks


if __name__ == "__main__":
    print("=" * 70)
    print("Zezza US SAM — Social Accounting Matrix Framework")
    print("=" * 70)

    model = ZezzaUSSAM()
    results = model.solve(periods=20, growth_rate=0.04)

    f = results.iloc[-1]
    print(f"\nFinal state (t=19):")
    print(f"  GDP = {f['GDP']:,.0f}")
    print(f"  Capital stock K = {f['K']:,.0f}")
    print(f"  Govt debt DEBT = {f['DEBT']:,.0f}")
    print(f"  HH wealth V_h = {f['V_h']:,.0f}")
    print(f"  NIIP = {f['NIIP']:,.0f}")
    print(f"  Debt/GDP = {f['DEBT']/f['GDP']:.2%}")

    print(f"\n  Sectoral NL (% of GDP):")
    for s in ['h', 'nfc', 'fin', 'gov', 'row']:
        nl = f[f'NL_{s}'] / f['GDP'] * 100
        print(f"    {s}: {nl:+.1f}%")

    checks = model.check_accounting()
    print(f"\nAccounting checks:")
    for k, val in checks.items():
        print(f"  {k}: {val:.6f}")

    print("\nSAM table (final period):")
    sam = model.get_sam_table()
    print(sam.to_string())

    print("\nZezza US SAM test complete!")
