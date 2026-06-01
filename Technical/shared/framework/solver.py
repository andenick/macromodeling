"""
SFC Model Solver
================

Solvers for Stock-Flow Consistent model equation systems.

Author: Claude (MacroModeling Project)
Date: 2025-10-10
Based on: Godley & Lavoie (2007, 2012) iterative solution method
"""

import numpy as np
import pandas as pd
from typing import Dict, Callable, Optional, Tuple
import warnings


class GaussSeidelSolver:
    """
    Gauss-Seidel iterative solver for SFC model equations.

    This solver iteratively evaluates the model equations until convergence,
    using the most recently computed values at each step (Gauss-Seidel method).

    Attributes:
    -----------
    max_iterations : int
        Maximum number of iterations
    tolerance : float
        Convergence tolerance
    damping : float
        Damping factor (0 < damping <= 1) to prevent oscillation
    verbose : bool
        Print convergence information

    """

    def __init__(
        self,
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        damping: float = 1.0,
        verbose: bool = False
    ):
        """
        Initialize Gauss-Seidel solver.

        Parameters:
        -----------
        max_iterations : int
            Maximum iterations before declaring non-convergence
        tolerance : float
            Convergence criterion: max absolute change < tolerance
        damping : float
            Damping factor: new_value = damping * computed + (1-damping) * old_value
        verbose : bool
            Print iteration information
        """
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping = damping
        self.verbose = verbose

    def solve_period(
        self,
        t: int,
        equations: Dict[str, Callable],
        variables: pd.DataFrame,
        parameters: Dict[str, float],
        exogenous: Dict[str, np.ndarray],
        equation_order: Optional[list] = None
    ) -> Tuple[Dict[str, float], bool, int]:
        """
        Solve model equations for a single time period.

        Parameters:
        -----------
        t : int
            Time period index
        equations : Dict[str, Callable]
            Dictionary of equations: {var_name: equation_function}
        variables : pd.DataFrame
            DataFrame of all variables (past and current period values)
        parameters : Dict[str, float]
            Model parameters
        exogenous : Dict[str, np.ndarray]
            Exogenous variable time series
        equation_order : list, optional
            Order in which to evaluate equations. If None, uses dictionary order.

        Returns:
        --------
        solution : Dict[str, float]
            Solved variable values for period t
        converged : bool
            Whether solution converged
        iterations : int
            Number of iterations taken
        """
        if equation_order is None:
            equation_order = list(equations.keys())

        # Initialize with previous period values or initial guesses
        if t > 0:
            current_values = {var: variables.loc[t-1, var] for var in equation_order}
        else:
            current_values = {var: 0.0 for var in equation_order}

        converged = False
        iteration = 0

        for iteration in range(self.max_iterations):
            max_change = 0.0
            old_values = current_values.copy()

            # Iterate through equations in specified order
            for var_name in equation_order:
                if var_name not in equations:
                    continue

                equation = equations[var_name]

                # Compute new value
                try:
                    new_value = equation(t, variables, parameters, exogenous)

                    # Apply damping
                    damped_value = (
                        self.damping * new_value +
                        (1 - self.damping) * old_values[var_name]
                    )

                    # Track maximum change
                    change = abs(damped_value - old_values[var_name])
                    max_change = max(max_change, change)

                    # Update value
                    current_values[var_name] = damped_value

                    # Update variables DataFrame for use in subsequent equations
                    variables.loc[t, var_name] = damped_value

                except Exception as e:
                    raise RuntimeError(
                        f"Error evaluating equation for '{var_name}' at t={t}: {str(e)}"
                    )

            # Check convergence
            if max_change < self.tolerance:
                converged = True
                if self.verbose:
                    print(f"  Period {t}: Converged in {iteration+1} iterations (max_change={max_change:.2e})")
                break

        if not converged:
            warnings.warn(
                f"Period {t}: Failed to converge after {self.max_iterations} iterations "
                f"(max_change={max_change:.2e})"
            )

        return current_values, converged, iteration + 1

    def __repr__(self) -> str:
        return (
            f"GaussSeidelSolver(max_iter={self.max_iterations}, "
            f"tol={self.tolerance}, damping={self.damping})"
        )


class _FastAccessor:
    """Numpy-backed accessor that supports .loc[t, 'varname'] syntax."""
    __slots__ = ('_data', '_idx', '_periods')

    def __init__(self, var_names, periods):
        self._idx = {name: i for i, name in enumerate(var_names)}
        self._data = np.zeros((periods, len(var_names)))
        self._periods = periods

    @property
    def loc(self):
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            t, name = key
            return self._data[t, self._idx[name]]
        return self._data[key]

    def __setitem__(self, key, value):
        if isinstance(key, tuple) and len(key) == 2:
            t, name = key
            self._data[t, self._idx[name]] = value
        else:
            self._data[key] = value

    @property
    def iloc(self):
        return self

    @property
    def columns(self):
        return list(self._idx.keys())

    def to_dataframe(self):
        return pd.DataFrame(self._data, columns=list(self._idx.keys()))


def simulate_model_fast(model, periods: int, max_iter: int = 500, tol: float = 1e-6) -> pd.DataFrame:
    """Fast SFC solver using numpy arrays instead of pandas DataFrames."""
    var_names = list(model.variables.keys())
    acc = _FastAccessor(var_names, periods)

    # Set initial values
    for name, var in model.variables.items():
        acc[0, name] = var.initial_value

    equations = model.get_equations_dict()
    eq_order = list(equations.keys())
    parameters = model.parameters
    exogenous = model.exogenous

    for t in range(1, periods):
        # Copy previous period as starting guess
        for name in var_names:
            acc[t, name] = acc[t-1, name]

        for iteration in range(max_iter):
            max_change = 0.0
            for var_name in eq_order:
                if var_name not in equations:
                    continue
                old_val = acc[t, var_name]
                try:
                    new_val = equations[var_name](t, acc, parameters, exogenous)
                    acc[t, var_name] = new_val
                    max_change = max(max_change, abs(new_val - old_val))
                except Exception:
                    pass
            if max_change < tol:
                break

    result = acc.to_dataframe()
    result.index.name = 'period'
    model.results = result
    return result


def simulate_model(
    model,
    periods: int,
    solver: Optional[GaussSeidelSolver] = None,
    equation_order: Optional[list] = None
) -> pd.DataFrame:
    """
    Simulate an SFC model over multiple periods.

    Parameters:
    -----------
    model : SFCModel
        The SFC model to simulate
    periods : int
        Number of periods to simulate
    solver : GaussSeidelSolver, optional
        Solver instance. If None, uses default solver.
    equation_order : list, optional
        Order in which to evaluate equations

    Returns:
    --------
    pd.DataFrame
        Simulation results with all variables over time

    Examples:
    ---------
    >>> model = ModelSIM()
    >>> results = simulate_model(model, periods=100)
    >>> print(results[['Y', 'C', 'T']].head())
    """
    if solver is None:
        solver = GaussSeidelSolver(
            max_iterations=1000,
            tolerance=1e-6,
            verbose=False
        )

    # Initialize results DataFrame
    variables = model.initialize_results(periods)
    equations = model.get_equations_dict()
    parameters = model.parameters
    exogenous = model.exogenous

    if solver.verbose:
        print(f"Simulating {model.name} for {periods} periods...")
        print(f"Endogenous variables: {len(equations)}")
        print(f"Parameters: {len(parameters)}")

    # Simulate period by period
    convergence_failures = 0

    for t in range(1, periods):  # Start from period 1 (period 0 is initial values)
        solution, converged, iterations = solver.solve_period(
            t=t,
            equations=equations,
            variables=variables,
            parameters=parameters,
            exogenous=exogenous,
            equation_order=equation_order
        )

        if not converged:
            convergence_failures += 1

        # Update results DataFrame
        for var_name, value in solution.items():
            variables.loc[t, var_name] = value

    if convergence_failures > 0:
        warnings.warn(
            f"Simulation completed with {convergence_failures} convergence failures out of {periods-1} periods."
        )
    elif solver.verbose:
        print(f"Simulation completed successfully for all {periods-1} periods.")

    # Store results in model
    model.results = variables

    return variables


def solve_steady_state(
    model,
    solver: Optional[GaussSeidelSolver] = None,
    max_periods: int = 500,
    steady_state_periods: int = 10,
    steady_state_tolerance: float = 1e-4
) -> Tuple[Dict[str, float], bool]:
    """
    Find the steady state of an SFC model.

    The steady state is defined as the point where all variables stop changing
    (or change by less than steady_state_tolerance for steady_state_periods).

    Parameters:
    -----------
    model : SFCModel
        The SFC model
    solver : GaussSeidelSolver, optional
        Solver instance
    max_periods : int
        Maximum periods to simulate
    steady_state_periods : int
        Number of periods with small changes to declare steady state
    steady_state_tolerance : float
        Tolerance for steady state (max change across all variables)

    Returns:
    --------
    steady_state_values : Dict[str, float]
        Steady state variable values
    found_steady_state : bool
        Whether a steady state was found

    """
    # Simulate the model
    results = simulate_model(model, periods=max_periods, solver=solver)

    # Check for steady state
    found_steady_state = False
    steady_state_values = None

    for t in range(steady_state_periods, max_periods):
        # Compute max absolute change over last steady_state_periods
        window = results.iloc[t-steady_state_periods:t+1]
        changes = window.diff().abs().max()
        max_change = changes.max()

        if max_change < steady_state_tolerance:
            found_steady_state = True
            steady_state_values = results.iloc[t].to_dict()
            break

    if not found_steady_state:
        # Return last period values even if not in steady state
        steady_state_values = results.iloc[-1].to_dict()
        warnings.warn(
            f"Steady state not found after {max_periods} periods. "
            f"Returning final period values (max_change={max_change:.2e})."
        )

    return steady_state_values, found_steady_state
