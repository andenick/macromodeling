"""
SFC Model Base Class
====================

Base class for Stock-Flow Consistent macroeconomic models.
Inherits from MacroModel (the cross-tradition base class).

Author: Claude (MacroModeling Project - SFC Family)
Date: 2025-10-10
Based on: Godley & Lavoie (2007, 2012) "Monetary Economics"
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Optional, Tuple
from dataclasses import dataclass, field

from .base_model import MacroModel, ModelVariable


class SFCModel(MacroModel):
    """
    Base class for Stock-Flow Consistent macroeconomic models.

    Extends MacroModel with SFC-specific features: balance sheet tracking,
    transaction flow matrix validation, and Gauss-Seidel iterative solving.

    All variable management, equation handling, and result storage
    are inherited from MacroModel.
    """

    tradition = "SFC"

    def __init__(self, name: str, description: str = ""):
        super().__init__(name, description)
        self.start_period: int = 0

    def setup_model(self) -> None:
        """Override in concrete SFC models to define variables and equations."""
        pass

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        """Solve via fast numpy-backed Gauss-Seidel iteration."""
        from .solver import simulate_model_fast
        return simulate_model_fast(self, periods)

    def __repr__(self) -> str:
        return f"SFCModel(name='{self.name}', vars={len(self.variables)}, eqs={len(self.equations)})"
