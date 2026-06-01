"""
Model SIM - The Simplest SFC Model
===================================

Implementation of the SIM model from Godley & Lavoie (2007, 2012) Chapter 3.

This is the simplest possible Stock-Flow Consistent model, featuring:
- 3 sectors: Households, Firms, Government
- No banks, no portfolio choice
- Pure flow model with government money
- Keynesian demand-determined output

Model Structure:
----------------
Endogenous variables: Y, YD, T, C, H_h, H_s
Exogenous variables: G (government spending)
Parameters: α1, α2, θ

Equations:
----------
1. Y = C + G                    (GDP identity)
2. YD = Y - T                   (Disposable income)
3. T = θ * Y                    (Tax function)
4. C = α1 * YD + α2 * H_h(-1)  (Consumption function)
5. H_h = H_h(-1) + YD - C      (Household wealth)
6. H_s = H_s(-1) + G - T       (Government debt)
7. H_h = H_s                    (Stock equilibrium)

Author: Claude (MacroModeling Project - SFC Family)
Date: 2025-10-10
Reference: Godley & Lavoie (2012), Chapter 3
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys
import os

# Add shared directory to path for framework imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))

from framework.sfc_model import SFCModel


class ModelSIM(SFCModel):
    """
    Model SIM - The Simplest SFC Model.

    A closed economy with government money and no banks.
    Demonstrates basic Stock-Flow Consistent accounting.

    Parameters:
    -----------
    alpha1 : float
        Propensity to consume out of disposable income (0 < alpha1 < 1)
    alpha2 : float
        Propensity to consume out of wealth (0 < alpha2 < alpha1)
    theta : float
        Tax rate (0 < theta < 1)
    G : float
        Government spending (exogenous)

    Example:
    --------
    >>> model = ModelSIM(alpha1=0.6, alpha2=0.4, theta=0.2, G=20.0)
    >>> from framework.solver import simulate_model
    >>> results = simulate_model(model, periods=100)
    >>> print(results[['Y', 'C', 'YD', 'H_h']].tail())
    """

    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': None,
        'consumption': 'C', 'wages': None,
    }
    SHOCK_MAP = {
        'fiscal': {'param': 'G', 'attr': 'G_value', 'relative': True},
    }
    CALIBRATION_MAP = {
        'C_Y': lambda ss: ss.get('C', 0) / max(ss.get('Y', 1), 1),
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model SIM", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 3",
            equations=[
                ModelEquation("3.7", r"C = \alpha_1 YD + \alpha_2 H_{h-1}", "Consumption function", ["C","YD","H_h"]),
                ModelEquation("3.6", r"T = \theta \cdot W \cdot N", "Proportional tax", ["T","Y"]),
                ModelEquation("3.9", r"\Delta H_h = YD - C", "Wealth accumulation", ["H_h","YD","C"]),
                ModelEquation("3.10", r"Y = C + G", "GDP identity", ["Y","C"]),
                ModelEquation("3.15", r"Y^* = G/\theta", "Steady-state fiscal stance", ["Y"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'govt_budget'],
        )

    def __init__(
        self,
        alpha1: float = 0.6,
        alpha2: float = 0.4,
        theta: float = 0.2,
        G: float = 20.0
    ):
        """
        Initialize Model SIM.

        Parameters:
        -----------
        alpha1 : float
            Propensity to consume out of income (marginal propensity to consume)
        alpha2 : float
            Propensity to consume out of wealth
        theta : float
            Tax rate on income
        G : float
            Government spending (constant)
        """
        super().__init__(
            name="Model SIM",
            description="Simplest SFC model (Godley & Lavoie Chapter 3)"
        )

        # Validate parameters
        if not (0 < alpha1 < 1):
            raise ValueError("alpha1 must be between 0 and 1")
        if not (0 < alpha2 < alpha1):
            raise ValueError("alpha2 must be between 0 and alpha1")
        if not (0 < theta < 1):
            raise ValueError("theta must be between 0 and 1")
        if G <= 0:
            raise ValueError("G must be positive")

        # Set exogenous variable (government spending)
        # For now, constant G, but we can make it time-varying later
        self.G_value = G

        # Set parameters
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('theta', theta)

        # Add variables
        self._add_variables()

        # Add equations
        self._add_equations()

    def _add_variables(self):
        """Add all model variables."""

        # Endogenous variables
        self.add_variable(
            'Y', 'Gross Domestic Product (income/output)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'YD', 'Disposable income',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'T', 'Taxes',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'C', 'Consumption',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'H_h', 'Household wealth (money holdings)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'H_s', 'Government debt (money supply)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        # Exogenous variables
        self.add_variable(
            'G', 'Government spending',
            var_type='exogenous', initial_value=self.G_value, units='billions'
        )

    def _add_equations(self):
        """Add model equations."""

        # Equation 1: Y = C + G
        def eq_Y(t, variables, parameters, exogenous):
            """GDP identity: Y = C + G"""
            C = variables.loc[t, 'C']
            G = self.G_value  # exogenous
            return C + G

        self.add_equation('Y', eq_Y)

        # Equation 2: T = θ * Y
        def eq_T(t, variables, parameters, exogenous):
            """Tax function"""
            theta = parameters['theta']
            Y = variables.loc[t, 'Y']
            return theta * Y

        self.add_equation('T', eq_T)

        # Equation 3: YD = Y - T
        def eq_YD(t, variables, parameters, exogenous):
            """Disposable income"""
            Y = variables.loc[t, 'Y']
            T = variables.loc[t, 'T']
            return Y - T

        self.add_equation('YD', eq_YD)

        # Equation 4: C = α1 * YD + α2 * H_h(-1)
        def eq_C(t, variables, parameters, exogenous):
            """Consumption function"""
            alpha1 = parameters['alpha1']
            alpha2 = parameters['alpha2']
            YD = variables.loc[t, 'YD']

            # Lagged household wealth
            if t > 0:
                H_h_lag = variables.loc[t-1, 'H_h']
            else:
                H_h_lag = 0.0

            return alpha1 * YD + alpha2 * H_h_lag

        self.add_equation('C', eq_C)

        # Equation 5: H_h = H_h(-1) + YD - C
        def eq_H_h(t, variables, parameters, exogenous):
            """Household wealth accumulation"""
            YD = variables.loc[t, 'YD']
            C = variables.loc[t, 'C']

            if t > 0:
                H_h_lag = variables.loc[t-1, 'H_h']
            else:
                H_h_lag = 0.0

            return H_h_lag + YD - C

        self.add_equation('H_h', eq_H_h)

        # Equation 6: H_s = H_s(-1) + G - T
        def eq_H_s(t, variables, parameters, exogenous):
            """Government debt (money supply)"""
            G = self.G_value
            T = variables.loc[t, 'T']

            if t > 0:
                H_s_lag = variables.loc[t-1, 'H_s']
            else:
                H_s_lag = 0.0

            return H_s_lag + G - T

        self.add_equation('H_s', eq_H_s)

    def set_government_spending(self, G: float):
        """
        Set government spending level.

        Parameters:
        -----------
        G : float
            Government spending
        """
        if G <= 0:
            raise ValueError("G must be positive")
        self.G_value = G
        self.variables['G'].initial_value = G

    def get_steady_state(self) -> Dict[str, float]:
        """
        Calculate analytical steady state values.

        In steady state, all stocks are constant, so flows must sum to zero.

        Returns:
        --------
        Dict[str, float]
            Steady state values for all variables
        """
        alpha1 = self.parameters['alpha1']
        alpha2 = self.parameters['alpha2']
        theta = self.parameters['theta']
        G = self.G_value

        # Steady state equations (derived analytically)
        # From Y = C + G and C = α1*YD + α2*H and YD = Y - T and T = θ*Y
        # and ΔH = 0 (steady state), we get:
        # Y = G / (theta + alpha2*(1-theta)/alpha1)
        # or more simply: Y = G / (1 - alpha1*(1-theta))

        Y_ss = G / (1 - alpha1 * (1 - theta))
        T_ss = theta * Y_ss
        YD_ss = Y_ss - T_ss
        C_ss = Y_ss - G
        H_ss = YD_ss / alpha2  # From C = α1*YD + α2*H and C = YD in steady state

        return {
            'Y': Y_ss,
            'YD': YD_ss,
            'T': T_ss,
            'C': C_ss,
            'H_h': H_ss,
            'H_s': H_ss,
            'G': G
        }

    def check_accounting_consistency(self, results: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Check accounting consistency of simulation results.

        Verifies:
        1. GDP identity: Y = C + G
        2. Household budget: H_h = H_h(-1) + YD - C
        3. Government budget: H_s = H_s(-1) + G - T
        4. Stock equilibrium: H_h = H_s

        Parameters:
        -----------
        results : pd.DataFrame, optional
            Simulation results. If None, uses self.results.

        Returns:
        --------
        pd.DataFrame
            DataFrame with residuals for each identity (should be ~0)
        """
        if results is None:
            results = self.results

        if results is None:
            raise ValueError("No results to check. Run simulation first.")

        checks = pd.DataFrame(index=results.index)

        # GDP identity: Y - C - G should be 0
        checks['GDP_identity'] = results['Y'] - results['C'] - results['G']

        # Disposable income: YD - (Y - T) should be 0
        checks['YD_identity'] = results['YD'] - (results['Y'] - results['T'])

        # Stock equilibrium: H_h - H_s should be 0
        checks['stock_equilibrium'] = results['H_h'] - results['H_s']

        # Household accumulation
        H_h_check = results['H_h'].diff() - (results['YD'] - results['C'])
        checks['household_accumulation'] = H_h_check

        # Government accumulation
        H_s_check = results['H_s'].diff() - (results['G'] - results['T'])
        checks['government_accumulation'] = H_s_check

        return checks

    def summary_stats(self) -> pd.DataFrame:
        """
        Get summary statistics from simulation results.

        Returns:
        --------
        pd.DataFrame
            Summary statistics for key variables
        """
        if self.results is None:
            raise ValueError("No results. Run simulation first.")

        # Compute some derived statistics
        stats = pd.DataFrame()

        # Get final period values
        final = self.results.iloc[-1]

        stats['variable'] = ['Y', 'C', 'G', 'T', 'YD', 'H_h', 'H_s']
        stats['final_value'] = [final[var] for var in stats['variable']]

        # Compute steady state
        ss = self.get_steady_state()
        stats['steady_state'] = [ss[var] for var in stats['variable']]

        # Compute ratios
        stats['pct_of_ss'] = (stats['final_value'] / stats['steady_state']) * 100

        return stats


# Example usage and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Model SIM - Testing and Example")
    print("=" * 80)
    print()

    # Create model with default parameters
    model = ModelSIM(alpha1=0.6, alpha2=0.4, theta=0.2, G=20.0)

    print(model.summary())
    print()

    # Compute steady state analytically
    ss = model.get_steady_state()
    print("Analytical Steady State:")
    for var, value in ss.items():
        print(f"  {var:5s} = {value:8.2f}")
    print()

    # Import solver and simulate
    from framework.solver import simulate_model

    print("Running simulation for 100 periods...")
    results = simulate_model(model, periods=100, solver=None)

    print("\nFirst 10 periods:")
    print(results[['Y', 'C', 'G', 'T', 'YD', 'H_h']].head(10))

    print("\nLast 10 periods (approaching steady state):")
    print(results[['Y', 'C', 'G', 'T', 'YD', 'H_h']].tail(10))

    # Check accounting consistency
    print("\nAccounting Consistency Checks:")
    checks = model.check_accounting_consistency()
    print(f"  Max absolute GDP identity residual: {checks['GDP_identity'].abs().max():.2e}")
    print(f"  Max absolute stock equilibrium residual: {checks['stock_equilibrium'].abs().max():.2e}")

    # Summary stats
    print("\nSummary Statistics:")
    print(model.summary_stats())

    print("\n" + "=" * 80)
    print("Model SIM test complete!")
    print("=" * 80)
