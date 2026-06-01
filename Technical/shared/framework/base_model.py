"""
Base Macroeconomic Model Class
===============================

Abstract base class for all macroeconomic model traditions.
Provides common infrastructure for variable/parameter management,
equation systems, result storage, and comparison utilities.

Subclasses:
  SFCModel  -- Stock-Flow Consistent (iterative Gauss-Seidel)
  DSGEModel -- Dynamic Stochastic General Equilibrium (planned)
  VARModel  -- Vector Autoregression (planned)
  IOModel   -- Input-Output (planned)

Author: Claude (MacroModeling Project)
Date: 2026-04-14
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Callable, Optional, Any
from dataclasses import dataclass, field


@dataclass
class ModelEquation:
    """A single equation in a macroeconomic model."""
    number: str
    latex: str
    description: str
    variables: List[str] = field(default_factory=list)
    source: str = ""


class OutputType:
    TIME_SERIES = "time_series"
    IRF = "irf"
    CONVERGENCE_PATH = "convergence"
    POLICY_FUNCTION = "policy_function"
    COMPARATIVE_STATIC = "comparative_static"


MECHANISMS = {
    'demand_determined': 'Output determined by aggregate demand',
    'supply_determined': 'Output determined by production function',
    'endogenous_money': 'Bank lending creates deposits',
    'exogenous_money': 'Central bank controls money supply',
    'wealth_effects': 'Consumption depends on accumulated wealth',
    'portfolio_choice': 'Households allocate across multiple assets',
    'balance_sheets': 'Every financial asset is a liability',
    'forward_expectations': 'Agents form expectations about future',
    'class_saving': 'Different saving rates for wages vs profits',
    'open_economy': 'International trade and capital flows',
    'financial_fragility': 'Debt dynamics can cause instability',
    'heterogeneous_agents': 'Agents differ in income or wealth',
    'innovation': 'Endogenous technical change',
    'govt_budget': 'Explicit government budget constraint',
    'central_bank': 'Interest rate or money supply rule',
    'inventory_adjustment': 'Firms hold buffer stock inventories',
    'markup_pricing': 'Prices set as markup over costs',
    'competing_claims': 'Inflation from conflicting wage/profit targets',
    'credit_rationing': 'Banks limit lending by borrower type',
}


@dataclass
class ModelCard:
    """Structured metadata for a macroeconomic model."""
    name: str
    tradition: str
    source_reference: str
    equations: List[ModelEquation] = field(default_factory=list)
    output_variables: Dict[str, str] = field(default_factory=dict)
    mechanisms: List[str] = field(default_factory=list)
    output_type: str = OutputType.TIME_SERIES
    has_prices: bool = False
    has_money: bool = False
    has_expectations: bool = False
    has_inventory: bool = False
    has_open_economy: bool = False
    time_structure: str = "discrete"
    solution_method: str = "iterative"

    @property
    def n_equations(self) -> int:
        return len(self.equations)

    def summary(self) -> str:
        features = []
        for attr in ('has_prices', 'has_money', 'has_expectations', 'has_inventory', 'has_open_economy'):
            if getattr(self, attr):
                features.append(attr.replace('has_', ''))
        mechs = f", mechs={len(self.mechanisms)}" if self.mechanisms else ""
        return (f"{self.name} [{self.tradition}]: {self.n_equations} eqs, "
                f"{len(self.output_variables)} outputs, "
                f"features=[{', '.join(features) or 'none'}]{mechs}, "
                f"{self.solution_method}")


def mechanism_matrix(models: list) -> 'pd.DataFrame':
    """Generate 53×19 mechanism matrix from model cards."""
    import pandas as pd
    rows = []
    for m in models:
        card = m.model_card()
        row = {'model': card.name, 'tradition': card.tradition}
        for mech in MECHANISMS:
            row[mech] = mech in card.mechanisms
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class ModelVariable:
    """Represents a variable in a macroeconomic model."""
    name: str
    description: str
    var_type: str  # 'endogenous', 'exogenous', 'parameter', 'state', 'control'
    initial_value: float = 0.0
    units: str = ""


class MacroModel(ABC):
    """
    Abstract base for all macroeconomic model implementations.

    Provides variable management, parameter handling, result storage,
    and output utilities shared across all model traditions.
    """

    # Each subclass should declare its tradition
    tradition: str = "generic"

    # Map standard response names to native output columns.
    OUTPUT_MAP: Dict[str, Optional[str]] = {
        'output': None, 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': None, 'investment': None, 'wages': None,
    }

    # Map shock types to model parameters. None = model can't accept this shock.
    SHOCK_MAP: Dict[str, Optional[Dict]] = {
        'fiscal': None, 'monetary': None, 'supply': None,
        'distribution': None, 'technology': None, 'behavioral': None,
    }

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.variables: Dict[str, ModelVariable] = {}
        self.equations: Dict[str, Callable] = {}
        self.parameters: Dict[str, float] = {}
        self.exogenous: Dict[str, np.ndarray] = {}
        self.results: Optional[pd.DataFrame] = None

        self.periods: int = 0
        self.is_calibrated: bool = False
        self._metadata: Dict[str, Any] = {}

    def add_variable(
        self,
        name: str,
        description: str,
        var_type: str = 'endogenous',
        initial_value: float = 0.0,
        units: str = ""
    ) -> None:
        self.variables[name] = ModelVariable(
            name=name,
            description=description,
            var_type=var_type,
            initial_value=initial_value,
            units=units
        )

    def add_equation(self, var_name: str, equation: Callable) -> None:
        if var_name not in self.variables:
            raise ValueError(f"Variable '{var_name}' not found. Add it first with add_variable().")
        self.equations[var_name] = equation

    def set_parameter(self, name: str, value: float) -> None:
        self.parameters[name] = value

    def set_exogenous(self, name: str, values: np.ndarray) -> None:
        self.exogenous[name] = values

    def get_equations_dict(self) -> Dict[str, Callable]:
        return self.equations.copy()

    def get_variable_list(self, var_type: Optional[str] = None) -> List[str]:
        if var_type is None:
            return list(self.variables.keys())
        return [n for n, v in self.variables.items() if v.var_type == var_type]

    def initialize_results(self, periods: int) -> pd.DataFrame:
        self.periods = periods
        var_names = list(self.variables.keys())
        self.results = pd.DataFrame(
            np.zeros((periods, len(var_names))),
            columns=var_names
        )
        self.results.index.name = 'period'
        for name, var in self.variables.items():
            self.results.loc[0, name] = var.initial_value
        return self.results

    def get_results(self) -> pd.DataFrame:
        if self.results is None:
            raise ValueError("Model has not been simulated yet.")
        return self.results.copy()

    def save_results(self, filepath: str, fmt: str = 'csv') -> None:
        if self.results is None:
            raise ValueError("Model has not been simulated yet.")
        if fmt == 'xlsx':
            self.results.to_excel(filepath, sheet_name='Results', index=True)
        elif fmt == 'csv':
            self.results.to_csv(filepath, index=True)
        elif fmt == 'parquet':
            self.results.to_parquet(filepath, index=True)
        else:
            raise ValueError(f"Unsupported format: {fmt}")

    def get_variable_info(self, name: str) -> ModelVariable:
        if name not in self.variables:
            raise ValueError(f"Variable '{name}' not found.")
        return self.variables[name]

    def model_card(self) -> 'ModelCard':
        """Return structured metadata about this model. Override for full detail."""
        return ModelCard(
            name=self.name, tradition=self.tradition,
            source_reference=self.description,
            output_variables={k: v for k, v in self.OUTPUT_MAP.items() if v is not None},
        )

    def get_steady_state(self) -> Dict[str, float]:
        """Return steady-state values. Override for analytical solutions.
        Default: solve for long horizon and return final period."""
        if self.results is None:
            self.solve(periods=300)
        r = self.results
        return {col: r[col].iloc[-1] for col in r.columns
                if isinstance(r[col].iloc[-1], (int, float, np.integer, np.floating))}

    @abstractmethod
    def setup_model(self) -> None:
        """Define variables, equations, and parameters for this model."""
        ...

    @abstractmethod
    def solve(self, periods: int, **kwargs) -> pd.DataFrame:
        """Solve/simulate the model for the given number of periods."""
        ...

    def set_metadata(self, key: str, value: Any) -> None:
        self._metadata[key] = value

    def summary(self) -> str:
        n_endo = len(self.get_variable_list('endogenous'))
        n_exo = len(self.get_variable_list('exogenous'))
        n_params = len(self.parameters)
        n_eqs = len(self.equations)

        lines = [
            f"Model: {self.name} [{self.tradition}]",
            f"Description: {self.description}",
            f"Variables: {n_endo} endogenous, {n_exo} exogenous",
            f"Parameters: {n_params}",
            f"Equations: {n_eqs}",
            f"Calibrated: {self.is_calibrated}",
            f"Simulated: {self.results is not None}",
        ]
        if self.results is not None:
            lines.append(f"Periods: {len(self.results)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(name='{self.name}', "
            f"tradition='{self.tradition}', "
            f"vars={len(self.variables)}, eqs={len(self.equations)})"
        )


def compare_models(
    models: List[MacroModel],
    variable: str,
    periods: Optional[int] = None
) -> pd.DataFrame:
    """
    Compare a single variable across multiple model simulations.

    Returns a DataFrame with one column per model, indexed by period.
    All models must have been solved before calling this.
    """
    frames = {}
    for model in models:
        results = model.get_results()
        if variable not in results.columns:
            raise ValueError(f"Variable '{variable}' not found in model '{model.name}'")
        col = results[variable]
        if periods is not None:
            col = col.iloc[:periods]
        frames[f"{model.name} [{model.tradition}]"] = col.values

    max_len = max(len(v) for v in frames.values())
    for k in frames:
        if len(frames[k]) < max_len:
            frames[k] = np.pad(frames[k], (0, max_len - len(frames[k])), constant_values=np.nan)

    df = pd.DataFrame(frames)
    df.index.name = 'period'
    return df
