"""
Institutional Sector Framework
================================

Represents institutional sectors (households, firms, government, banks, RoW)
with their balance sheets, behavioral equations, and accounting constraints.

Enables model construction from sector definitions as an alternative to
the per-equation approach used in individual model files.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field


@dataclass
class Asset:
    """A financial asset or liability held by a sector."""
    name: str
    holder: str
    issuer: str
    rate_variable: str = ""
    initial_value: float = 0.0


class Sector:
    """An institutional sector with balance sheet and behavioral equations."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.assets: Dict[str, float] = {}
        self.liabilities: Dict[str, float] = {}
        self.income_flows: Dict[str, float] = {}
        self.expenditure_flows: Dict[str, float] = {}
        self.behavioral_equations: Dict[str, Callable] = {}
        self.variables: Dict[str, float] = {}

    def add_asset(self, name: str, value: float = 0.0) -> None:
        self.assets[name] = value

    def add_liability(self, name: str, value: float = 0.0) -> None:
        self.liabilities[name] = value

    def add_income(self, name: str, value: float = 0.0) -> None:
        self.income_flows[name] = value

    def add_expenditure(self, name: str, value: float = 0.0) -> None:
        self.expenditure_flows[name] = value

    def net_worth(self) -> float:
        return sum(self.assets.values()) - sum(self.liabilities.values())

    def net_income(self) -> float:
        return sum(self.income_flows.values()) - sum(self.expenditure_flows.values())

    def net_lending(self) -> float:
        return self.net_income()

    def balance_sheet_row(self) -> Dict[str, float]:
        row = {}
        for a, v in self.assets.items():
            row[a] = v
        for l, v in self.liabilities.items():
            row[l] = -v
        row['net_worth'] = self.net_worth()
        return row

    def __repr__(self) -> str:
        return (f"Sector('{self.name}', assets={len(self.assets)}, "
                f"liabilities={len(self.liabilities)}, NW={self.net_worth():.1f})")


class Economy:
    """Collection of sectors with aggregate consistency checks."""

    def __init__(self, name: str = "Economy"):
        self.name = name
        self.sectors: Dict[str, Sector] = {}

    def add_sector(self, sector: Sector) -> None:
        self.sectors[sector.name] = sector

    def get_sector(self, name: str) -> Sector:
        return self.sectors[name]

    def aggregate_balance_sheet(self) -> pd.DataFrame:
        rows = {}
        for name, sector in self.sectors.items():
            rows[name] = sector.balance_sheet_row()
        df = pd.DataFrame(rows).T.fillna(0)
        df.loc['Total'] = df.sum()
        return df

    def check_consistency(self) -> Dict[str, float]:
        checks = {}
        total_nl = sum(s.net_lending() for s in self.sectors.values())
        checks['net_lending_sum'] = total_nl
        checks['n_sectors'] = len(self.sectors)
        return checks

    def sectoral_balances(self) -> pd.Series:
        return pd.Series({name: s.net_lending() for name, s in self.sectors.items()})

    @classmethod
    def from_sam(cls, sectors: List[str], flows: Dict[str, Dict[str, float]]) -> 'Economy':
        """Construct an economy from a Social Accounting Matrix specification."""
        econ = cls()
        for s_name in sectors:
            econ.add_sector(Sector(s_name))

        for flow_name, sector_values in flows.items():
            for s_name, value in sector_values.items():
                if s_name in econ.sectors:
                    if value > 0:
                        econ.sectors[s_name].add_income(flow_name, value)
                    else:
                        econ.sectors[s_name].add_expenditure(flow_name, -value)

        return econ

    def __repr__(self) -> str:
        return f"Economy('{self.name}', {len(self.sectors)} sectors)"
