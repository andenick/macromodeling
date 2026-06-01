"""
MacroModeling - Shared Framework
=================================

Cross-tradition modeling infrastructure plus SFC-specific components.

Modules:
  base_model   - MacroModel abstract base, compare_models utility
  sfc_model    - SFCModel (inherits MacroModel)
  sector       - Institutional sector representation
  accounting   - Balance sheet and transaction flow matrices
  solver       - Gauss-Seidel equation system solver
  validator    - Stock-flow consistency validation
"""

from .base_model import MacroModel, ModelVariable, compare_models
from .sfc_model import SFCModel
from .sector import Sector
from .accounting import (BalanceSheetMatrix, TransactionFlowMatrix,
                         check_balance_sheet_identity, check_stock_flow_consistency,
                         check_sectoral_balances)
from .solver import GaussSeidelSolver, simulate_model
from .validator import ModelValidator

__all__ = [
    'MacroModel',
    'ModelVariable',
    'compare_models',
    'SFCModel',
    'Sector',
    'BalanceSheetMatrix',
    'TransactionFlowMatrix',
    'check_balance_sheet_identity',
    'check_stock_flow_consistency',
    'check_sectoral_balances',
    'GaussSeidelSolver',
    'simulate_model',
    'ModelValidator',
]

__version__ = '1.0.0'
