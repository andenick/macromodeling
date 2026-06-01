"""
SFC Accounting Framework
=========================

Balance sheet matrix and transaction flow matrix validation
for Stock-Flow Consistent models. Verifies that:
- Column sums in the balance sheet equal zero (every asset is someone's liability)
- Row sums in the transaction flow matrix equal zero (every flow has a counterpart)
- Stock-flow consistency holds (change in stocks = sum of flows + revaluations)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class BalanceSheetMatrix:
    """Balance sheet matrix for SFC models.

    Columns = sectors, rows = assets/liabilities.
    Each row must sum to zero (every financial asset is some sector's liability).
    """

    def __init__(self, sectors: List[str], assets: List[str]):
        self.sectors = sectors
        self.assets = assets
        self.matrix = pd.DataFrame(0.0, index=assets, columns=sectors)

    def set_entry(self, asset: str, sector: str, value: float) -> None:
        self.matrix.loc[asset, sector] = value

    def from_dict(self, entries: Dict[Tuple[str, str], float]) -> None:
        for (asset, sector), value in entries.items():
            self.matrix.loc[asset, sector] = value

    def check_row_sums(self, tol: float = 1e-6) -> pd.Series:
        row_sums = self.matrix.sum(axis=1)
        return row_sums

    def is_consistent(self, tol: float = 1e-6) -> bool:
        row_sums = self.check_row_sums()
        return (row_sums.abs() < tol).all()

    def net_worth(self) -> pd.Series:
        return self.matrix.sum(axis=0)

    def __repr__(self) -> str:
        return f"BalanceSheetMatrix({len(self.assets)} assets x {len(self.sectors)} sectors)"

    def to_dataframe(self) -> pd.DataFrame:
        df = self.matrix.copy()
        df['Row Sum'] = df.sum(axis=1)
        return df


class TransactionFlowMatrix:
    """Transaction flow matrix for SFC models.

    Columns = sectors (current + capital accounts), rows = transaction types.
    Each row must sum to zero (every payment has a receipt).
    """

    def __init__(self, sectors: List[str], transactions: List[str]):
        self.sectors = sectors
        self.transactions = transactions
        self.matrix = pd.DataFrame(0.0, index=transactions, columns=sectors)

    def set_entry(self, transaction: str, sector: str, value: float) -> None:
        self.matrix.loc[transaction, sector] = value

    def from_dict(self, entries: Dict[Tuple[str, str], float]) -> None:
        for (txn, sector), value in entries.items():
            self.matrix.loc[txn, sector] = value

    def check_row_sums(self, tol: float = 1e-6) -> pd.Series:
        return self.matrix.sum(axis=1)

    def is_consistent(self, tol: float = 1e-6) -> bool:
        row_sums = self.check_row_sums()
        return (row_sums.abs() < tol).all()

    def check_column_sums(self) -> pd.Series:
        return self.matrix.sum(axis=0)

    def __repr__(self) -> str:
        return f"TransactionFlowMatrix({len(self.transactions)} txns x {len(self.sectors)} sectors)"

    def to_dataframe(self) -> pd.DataFrame:
        df = self.matrix.copy()
        df['Row Sum'] = df.sum(axis=1)
        return df


def check_balance_sheet_identity(results: pd.DataFrame,
                                  assets: Dict[str, str],
                                  liabilities: Dict[str, str],
                                  tol: float = 1e-4) -> pd.DataFrame:
    """Check that total assets = total liabilities + net worth for each period.

    Args:
        results: Model simulation DataFrame
        assets: {name: column_name} for asset variables
        liabilities: {name: column_name} for liability variables
        tol: tolerance for identity check

    Returns:
        DataFrame with identity residuals per period
    """
    total_assets = sum(results[col] for col in assets.values() if col in results.columns)
    total_liabilities = sum(results[col] for col in liabilities.values() if col in results.columns)
    residual = total_assets - total_liabilities
    return pd.DataFrame({'residual': residual, 'passes': residual.abs() < tol})


def check_stock_flow_consistency(results: pd.DataFrame,
                                  stock: str,
                                  flows: List[str],
                                  signs: Optional[List[int]] = None,
                                  tol: float = 1e-4) -> pd.DataFrame:
    """Check that change in stock = sum of signed flows.

    Args:
        results: Model simulation DataFrame
        stock: Column name for the stock variable
        flows: Column names for flow variables
        signs: +1 or -1 for each flow (default all +1)
        tol: tolerance

    Returns:
        DataFrame with residuals per period
    """
    if signs is None:
        signs = [1] * len(flows)

    delta_stock = results[stock].diff()
    total_flows = sum(s * results[f] for s, f in zip(signs, flows) if f in results.columns)
    residual = delta_stock - total_flows
    residual.iloc[0] = 0
    return pd.DataFrame({
        'delta_stock': delta_stock,
        'total_flows': total_flows,
        'residual': residual,
        'passes': residual.abs() < tol
    })


def check_sectoral_balances(results: pd.DataFrame,
                             sector_nl_columns: List[str],
                             tol: float = 1e-4) -> pd.DataFrame:
    """Check that sectoral net lending sums to zero each period.

    Args:
        results: Model simulation DataFrame
        sector_nl_columns: Column names for each sector's net lending
        tol: tolerance

    Returns:
        DataFrame with sum and pass/fail per period
    """
    nl_sum = sum(results[col] for col in sector_nl_columns if col in results.columns)
    return pd.DataFrame({
        'nl_sum': nl_sum,
        'passes': nl_sum.abs() < tol
    })
