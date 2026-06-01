"""
Model PC - Portfolio Choice Model
==================================

Implementation of the PC model from Godley & Lavoie (2007, 2012) Chapter 4.

This extends Model SIM by adding:
- Portfolio choice between money and government bonds
- Interest rates on government bonds
- Central bank operations
- Household wealth allocation decisions

Model Structure:
----------------
Endogenous variables: Y, YD, T, C, V, H_h, H_s, B_h, B_s, B_cb
Exogenous variables: G (government spending), r (interest rate)
Parameters: α1, α2, θ, λ0, λ1, λ2

Key Innovation over SIM:
Households now choose how to allocate wealth (V) between:
- Money (H_h): zero interest, liquid
- Bonds (B_h): pays interest r, less liquid

Equations:
----------
1. Y = C + G                              (GDP identity)
2. YD = Y - T + r(-1)*B_h(-1)            (Disposable income with interest)
3. T = θ*(Y + r(-1)*B_h(-1))             (Tax function)
4. V = V(-1) + (YD - C)                  (Wealth accumulation)
5. C = α1*YD + α2*V(-1)                  (Consumption function)
6. B_h = V*(λ0 + λ1*r - λ2*(YD/V))       (Portfolio choice - bonds)
7. H_h = V - B_h                         (Money holdings - residual)
8. B_s = B_s(-1) + (G + r(-1)*B_s(-1)) - (T + r(-1)*B_cb(-1))  (Govt bonds)
9. H_s = H_s(-1) + (B_cb - B_cb(-1))     (Money supply)
10. B_cb = B_s - B_h                      (Central bank holdings)

Author: Claude (MacroModeling Project - SFC Family)
Date: 2025-10-10
Reference: Godley & Lavoie (2012), Chapter 4
Sources: Gennaro Zezza EViews code, kennt/monetary-economics
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys
import os

# Add shared directory to path for framework imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'shared'))

from framework.sfc_model import SFCModel


class ModelPC(SFCModel):
    """
    Model PC - Portfolio Choice Model.

    A closed economy with government money, bonds, and central bank.
    Introduces portfolio allocation decisions by households.

    Parameters:
    -----------
    alpha1 : float
        Propensity to consume out of disposable income (0 < alpha1 < 1)
    alpha2 : float
        Propensity to consume out of wealth (0 < alpha2 < alpha1)
    theta : float
        Tax rate (0 < theta < 1)
    lambda0 : float
        Autonomous demand for bonds (portfolio parameter)
    lambda1 : float
        Interest rate sensitivity of bond demand (> 0)
    lambda2 : float
        Income-to-wealth ratio sensitivity (> 0)
    G : float
        Government spending (exogenous)
    r : float
        Interest rate on bonds (exogenous, constant for now)

    Example:
    --------
    >>> model = ModelPC(alpha1=0.6, alpha2=0.4, theta=0.2,
    ...                  lambda0=0.635, lambda1=0.05, lambda2=0.01,
    ...                  G=20.0, r=0.025)
    >>> from framework.solver import simulate_model
    >>> results = simulate_model(model, periods=100)
    >>> print(results[['Y', 'C', 'YD', 'V', 'B_h', 'H_h']].tail())
    """

    OUTPUT_MAP = {
        'output': 'Y', 'employment': None, 'inflation': None,
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'C',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Model PC", tradition="SFC",
            source_reference="Godley & Lavoie (2007) Ch. 4",
            has_money=True,
            equations=[
                ModelEquation("4.2", r"YD = Y - T + r_{-1} B_{h-1}", "Disposable income with interest", ["YD","Y","T"]),
                ModelEquation("4.5", r"C = \alpha_1 YD + \alpha_2 V_{-1}", "Consumption", ["C","YD","V"]),
                ModelEquation("4.7", r"B_h/V = \lambda_0 + \lambda_1 r - \lambda_2 (YD/V)", "Tobin portfolio", ["B_h","V"]),
                ModelEquation("4.6", r"H_h = V - B_h", "Money as residual", ["H_h","V","B_h"]),
                ModelEquation("4.8", r"\Delta B_s = (G + r_{-1}B_{s-1}) - (T + r_{-1}B_{cb-1})", "Govt budget", ["B_s"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'wealth_effects', 'balance_sheets', 'portfolio_choice', 'govt_budget', 'central_bank'],
        )

    def __init__(
        self,
        alpha1: float = 0.6,
        alpha2: float = 0.4,
        theta: float = 0.2,
        lambda0: float = 0.635,
        lambda1: float = 0.05,
        lambda2: float = 0.01,
        G: float = 20.0,
        r: float = 0.025
    ):
        """
        Initialize Model PC.

        Parameters:
        -----------
        alpha1 : float
            Propensity to consume out of income
        alpha2 : float
            Propensity to consume out of wealth
        theta : float
            Tax rate on income (including interest income)
        lambda0 : float
            Autonomous component of bond demand
        lambda1 : float
            Sensitivity of bond demand to interest rate
        lambda2 : float
            Sensitivity of bond demand to income/wealth ratio
        G : float
            Government spending (constant)
        r : float
            Interest rate on bonds (constant for now)
        """
        super().__init__(
            name="Model PC",
            description="Portfolio Choice Model (Godley & Lavoie Chapter 4)"
        )

        # Validate parameters
        if not (0 < alpha1 < 1):
            raise ValueError("alpha1 must be between 0 and 1")
        if not (0 < alpha2 < alpha1):
            raise ValueError("alpha2 must be between 0 and alpha1")
        if not (0 < theta < 1):
            raise ValueError("theta must be between 0 and 1")
        if lambda1 <= 0:
            raise ValueError("lambda1 must be positive")
        if lambda2 <= 0:
            raise ValueError("lambda2 must be positive")
        if G <= 0:
            raise ValueError("G must be positive")
        if r < 0:
            raise ValueError("r must be non-negative")

        # Set exogenous variables
        self.G_value = G
        self.r_value = r

        # Set parameters
        self.set_parameter('alpha1', alpha1)
        self.set_parameter('alpha2', alpha2)
        self.set_parameter('theta', theta)
        self.set_parameter('lambda0', lambda0)
        self.set_parameter('lambda1', lambda1)
        self.set_parameter('lambda2', lambda2)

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
            'YD', 'Disposable income (including interest income)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'T', 'Taxes (on income and interest)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'C', 'Consumption',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'V', 'Household wealth (total net worth)',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'H_h', 'Household money holdings',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'H_s', 'Money supply',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'B_h', 'Household bond holdings',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'B_s', 'Government bonds outstanding',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        self.add_variable(
            'B_cb', 'Central bank bond holdings',
            var_type='endogenous', initial_value=0.0, units='billions'
        )

        # Exogenous variables
        self.add_variable(
            'G', 'Government spending',
            var_type='exogenous', initial_value=self.G_value, units='billions'
        )

        self.add_variable(
            'r', 'Interest rate on bonds',
            var_type='exogenous', initial_value=self.r_value, units='rate'
        )

    def _add_equations(self):
        """Add model equations."""

        # Equation 1: Y = C + G
        def eq_Y(t, variables, parameters, exogenous):
            """GDP identity"""
            C = variables.loc[t, 'C']
            G = self.G_value
            return C + G

        self.add_equation('Y', eq_Y)

        # Equation 2: T = θ*(Y + r(-1)*B_h(-1))
        def eq_T(t, variables, parameters, exogenous):
            """Tax function (on income and interest)"""
            theta = parameters['theta']
            Y = variables.loc[t, 'Y']
            r = self.r_value

            if t > 0:
                B_h_lag = variables.loc[t-1, 'B_h']
                interest_income = r * B_h_lag
            else:
                interest_income = 0.0

            return theta * (Y + interest_income)

        self.add_equation('T', eq_T)

        # Equation 3: YD = Y - T + r(-1)*B_h(-1)
        def eq_YD(t, variables, parameters, exogenous):
            """Disposable income (including interest income)"""
            Y = variables.loc[t, 'Y']
            T = variables.loc[t, 'T']
            r = self.r_value

            if t > 0:
                B_h_lag = variables.loc[t-1, 'B_h']
                interest_income = r * B_h_lag
            else:
                interest_income = 0.0

            return Y - T + interest_income

        self.add_equation('YD', eq_YD)

        # Equation 4: V = V(-1) + YD - C
        def eq_V(t, variables, parameters, exogenous):
            """Wealth accumulation"""
            YD = variables.loc[t, 'YD']
            C = variables.loc[t, 'C']

            if t > 0:
                V_lag = variables.loc[t-1, 'V']
            else:
                V_lag = 0.0

            return V_lag + YD - C

        self.add_equation('V', eq_V)

        # Equation 5: C = α1*YD + α2*V(-1)
        def eq_C(t, variables, parameters, exogenous):
            """Consumption function"""
            alpha1 = parameters['alpha1']
            alpha2 = parameters['alpha2']
            YD = variables.loc[t, 'YD']

            if t > 0:
                V_lag = variables.loc[t-1, 'V']
            else:
                V_lag = 0.0

            return alpha1 * YD + alpha2 * V_lag

        self.add_equation('C', eq_C)

        # Equation 6: B_h = V*(λ0 + λ1*r - λ2*(YD/V))
        def eq_B_h(t, variables, parameters, exogenous):
            """Portfolio choice - demand for bonds"""
            lambda0 = parameters['lambda0']
            lambda1 = parameters['lambda1']
            lambda2 = parameters['lambda2']
            V = variables.loc[t, 'V']
            YD = variables.loc[t, 'YD']
            r = self.r_value

            # Avoid division by zero
            if V > 0.001:  # Small threshold
                yd_v_ratio = YD / V
            else:
                yd_v_ratio = 0.0

            bond_share = lambda0 + lambda1 * r - lambda2 * yd_v_ratio

            # Ensure bond share is between 0 and 1
            bond_share = max(0.0, min(1.0, bond_share))

            return V * bond_share

        self.add_equation('B_h', eq_B_h)

        # Equation 7: H_h = V - B_h
        def eq_H_h(t, variables, parameters, exogenous):
            """Money holdings (residual from wealth allocation)"""
            V = variables.loc[t, 'V']
            B_h = variables.loc[t, 'B_h']
            return V - B_h

        self.add_equation('H_h', eq_H_h)

        # Equation 8: B_s = B_s(-1) + (G + r(-1)*B_s(-1)) - (T + r(-1)*B_cb(-1))
        def eq_B_s(t, variables, parameters, exogenous):
            """Government bonds outstanding"""
            G = self.G_value
            T = variables.loc[t, 'T']
            r = self.r_value

            if t > 0:
                B_s_lag = variables.loc[t-1, 'B_s']
                B_cb_lag = variables.loc[t-1, 'B_cb']
                govt_interest = r * B_s_lag
                cb_interest = r * B_cb_lag
            else:
                B_s_lag = 0.0
                govt_interest = 0.0
                cb_interest = 0.0

            return B_s_lag + (G + govt_interest) - (T + cb_interest)

        self.add_equation('B_s', eq_B_s)

        # Equation 9: H_s = H_s(-1) + (B_cb - B_cb(-1))
        def eq_H_s(t, variables, parameters, exogenous):
            """Money supply (changes with central bank operations)"""
            B_cb = variables.loc[t, 'B_cb']

            if t > 0:
                H_s_lag = variables.loc[t-1, 'H_s']
                B_cb_lag = variables.loc[t-1, 'B_cb']
            else:
                H_s_lag = 0.0
                B_cb_lag = 0.0

            return H_s_lag + (B_cb - B_cb_lag)

        self.add_equation('H_s', eq_H_s)

        # Equation 10: B_cb = B_s - B_h
        def eq_B_cb(t, variables, parameters, exogenous):
            """Central bank bond holdings (residual)"""
            B_s = variables.loc[t, 'B_s']
            B_h = variables.loc[t, 'B_h']
            return B_s - B_h

        self.add_equation('B_cb', eq_B_cb)

    def set_government_spending(self, G: float):
        """Set government spending level."""
        if G <= 0:
            raise ValueError("G must be positive")
        self.G_value = G
        self.variables['G'].initial_value = G

    def set_interest_rate(self, r: float):
        """Set interest rate on bonds."""
        if r < 0:
            raise ValueError("r must be non-negative")
        self.r_value = r
        self.variables['r'].initial_value = r

    def check_accounting_consistency(self, results: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Check accounting consistency of simulation results.

        Verifies:
        1. GDP identity: Y = C + G
        2. Wealth identity: V = H_h + B_h
        3. Bond market clearing: B_s = B_h + B_cb
        4. Money market clearing: H_s = H_h
        5. Wealth accumulation: ΔV = YD - C

        Parameters:
        -----------
        results : pd.DataFrame, optional
            Simulation results

        Returns:
        --------
        pd.DataFrame
            Residuals for each identity
        """
        if results is None:
            results = self.results

        if results is None:
            raise ValueError("No results to check. Run simulation first.")

        checks = pd.DataFrame(index=results.index)

        # GDP identity
        checks['GDP_identity'] = results['Y'] - results['C'] - results['G']

        # Wealth identity
        checks['wealth_identity'] = results['V'] - results['H_h'] - results['B_h']

        # Bond market clearing
        checks['bond_market'] = results['B_s'] - results['B_h'] - results['B_cb']

        # Money market clearing
        checks['money_market'] = results['H_s'] - results['H_h']

        # Wealth accumulation
        V_change = results['V'].diff()
        wealth_accumulation = results['YD'] - results['C']
        checks['wealth_accumulation'] = V_change - wealth_accumulation

        return checks

    def get_portfolio_statistics(self) -> pd.DataFrame:
        """
        Get portfolio allocation statistics.

        Returns:
        --------
        pd.DataFrame
            Portfolio shares and ratios over time
        """
        if self.results is None:
            raise ValueError("No results. Run simulation first.")

        stats = pd.DataFrame(index=self.results.index)

        # Portfolio shares
        stats['money_share'] = self.results['H_h'] / self.results['V']
        stats['bond_share'] = self.results['B_h'] / self.results['V']

        # Ratios
        stats['wealth_to_income'] = self.results['V'] / self.results['YD']
        stats['interest_income'] = self.r_value * self.results['B_h'].shift(1)
        stats['interest_to_yd'] = stats['interest_income'] / self.results['YD']

        return stats


# Example usage and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Model PC - Testing and Example")
    print("=" * 80)
    print()

    # Create model with standard parameters
    model = ModelPC(
        alpha1=0.6,
        alpha2=0.4,
        theta=0.2,
        lambda0=0.635,
        lambda1=5.0,
        lambda2=0.01,
        G=20.0,
        r=0.025
    )

    print(model.summary())
    print()

    # Import solver and simulate
    from framework.solver import simulate_model

    print("Running simulation for 100 periods...")
    results = simulate_model(model, periods=100, solver=None)

    print("\nFirst 10 periods:")
    print(results[['Y', 'C', 'YD', 'V', 'B_h', 'H_h', 'r']].head(10))

    print("\nLast 10 periods (approaching steady state):")
    print(results[['Y', 'C', 'YD', 'V', 'B_h', 'H_h', 'r']].tail(10))

    # Check accounting consistency
    print("\nAccounting Consistency Checks:")
    checks = model.check_accounting_consistency()
    for col in checks.columns:
        max_residual = checks[col].abs().max()
        print(f"  Max absolute {col} residual: {max_residual:.2e}")

    # Portfolio statistics
    print("\nPortfolio Statistics (final period):")
    portfolio = model.get_portfolio_statistics()
    final = portfolio.iloc[-1]
    print(f"  Money share: {final['money_share']:.1%}")
    print(f"  Bond share: {final['bond_share']:.1%}")
    print(f"  Wealth/Income ratio: {final['wealth_to_income']:.2f}")
    print(f"  Interest income/YD: {final['interest_to_yd']:.1%}")

    print("\n" + "=" * 80)
    print("Model PC test complete!")
    print("=" * 80)
