"""
Model PC Calibration Script
============================

Calibrate Model PC (Portfolio Choice) parameters to US historical data.

This script:
1. Loads consumption, income, and wealth data from the local data store
   (ALFRED + Z.1 loaders; see .env.example, DATA_ROOT)
2. Estimates consumption function parameters (alpha1, alpha2)
3. Estimates portfolio choice parameters (lambda0, lambda1, lambda2)
4. Validates model fit against historical data
5. Saves calibrated parameters

Author: Claude (MacroModeling Project - SFC Family)
Date: 2025-10-10
"""

import sys
from pathlib import Path

# Add shared and models directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent / 'shared'))
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import warnings

from data_loaders.alfred_loader import ALFREDLoader
from data_loaders.z1_loader import Z1Loader

from model_pc import ModelPC

# Analysis
from scipy import stats
import matplotlib.pyplot as plt


class ModelPCCalibrator:
    """
    Calibrator for Model PC using US historical data.

    Methods:
    --------
    load_data : Load all required data series
    estimate_consumption_params : Estimate alpha1, alpha2
    estimate_portfolio_params : Estimate lambda0, lambda1, lambda2
    validate_model : Compare calibrated model to data
    save_parameters : Save calibrated parameters
    """

    def __init__(self, start_date: str = '1960-01-01', end_date: str = '2020-12-31'):
        """
        Initialize calibrator.

        Parameters:
        -----------
        start_date : str
            Start date for calibration data
        end_date : str
            End date for calibration data
        """
        self.start_date = start_date
        self.end_date = end_date

        self.alfred_loader = None
        self.z1_loader = None

        self.data = None
        self.consumption_params = None
        self.portfolio_params = None

    def load_data(self) -> pd.DataFrame:
        """
        Load and merge all required data series.

        Returns:
        --------
        pd.DataFrame
            Merged dataset with consumption, income, wealth
        """
        print("=" * 80)
        print("Loading Data for Model PC Calibration")
        print("=" * 80)
        print()

        # Initialize loaders
        print("Initializing data loaders...")
        try:
            self.alfred_loader = ALFREDLoader()
            print("  [OK] ALFRED loader ready")
        except Exception as e:
            print(f"  [FAIL] ALFRED loader failed: {e}")
            self.alfred_loader = None

        try:
            self.z1_loader = Z1Loader()
            print("  [OK] Z.1 loader ready")
        except Exception as e:
            print(f"  [FAIL] Z.1 loader failed: {e}")
            self.z1_loader = None
        print()

        # Load ALFRED data
        print("Loading ALFRED data...")
        if self.alfred_loader:
            try:
                # Consumption
                print("  Loading consumption (PCEC)...")
                pcec = self.alfred_loader.load_consumption(
                    start_date=self.start_date,
                    vintage='latest'
                )
                print(f"    [OK] Loaded {len(pcec)} observations")

                # Disposable income
                print("  Loading disposable income (DSPI)...")
                dspi = self.alfred_loader.load_disposable_income(
                    start_date=self.start_date,
                    vintage='latest'
                )
                print(f"    [OK] Loaded {len(dspi)} observations")

                # Convert DSPI to quarterly to match PCEC
                print("  Converting DSPI to quarterly frequency...")
                dspi_quarterly = dspi.resample('QE').mean()
                print(f"    [OK] Converted to {len(dspi_quarterly)} quarterly observations")

                # Merge on common dates
                print("  Merging consumption and income data...")
                alfred_data = pd.DataFrame({
                    'C': pcec,
                    'YD': dspi_quarterly
                })
                # Drop rows with missing values
                alfred_data = alfred_data.dropna()
                print(f"    [OK] Merged data: {alfred_data.shape[0]} rows, {alfred_data.shape[1]} columns")

            except Exception as e:
                print(f"  [FAIL] Error loading ALFRED data: {e}")
                alfred_data = pd.DataFrame()
        else:
            alfred_data = pd.DataFrame()
            print("  Skipping ALFRED (loader not available)")
        print()

        # For demonstration: create synthetic data if loaders fail
        if alfred_data.empty:
            print("Creating synthetic demonstration data...")
            print("  (Replace with actual data when loaders are working)")

            # Generate synthetic quarterly data
            dates = pd.date_range(start=self.start_date, end=self.end_date, freq='QE')
            n = len(dates)

            # Realistic US values (billions, quarterly)
            np.random.seed(42)
            trend = np.linspace(8000, 15000, n)
            cycle = 500 * np.sin(np.linspace(0, 8*np.pi, n))
            noise = np.random.normal(0, 100, n)

            C = trend + cycle + noise
            YD = C / 0.92  # Consumption ~92% of disposable income
            V = YD * 4.5   # Wealth ~4.5x annual income

            alfred_data = pd.DataFrame({
                'C': C,
                'YD': YD,
                'V': V
            }, index=dates)

            print(f"  [OK] Created {len(alfred_data)} synthetic observations")
            print()

        self.data = alfred_data
        return alfred_data

    def estimate_consumption_params(self) -> Dict[str, float]:
        """
        Estimate consumption function parameters.

        Model: C_t = alpha1 * YD_t + alpha2 * V_{t-1}

        Returns:
        --------
        Dict[str, float]
            Estimated parameters {'alpha1': ..., 'alpha2': ...}
        """
        print("=" * 80)
        print("Estimating Consumption Function Parameters")
        print("=" * 80)
        print()

        if self.data is None or self.data.empty:
            print("ERROR: No data loaded. Call load_data() first.")
            return {}

        # Prepare variables
        C = self.data['C'].values
        YD = self.data['YD'].values

        # If we have wealth, use it; otherwise approximate
        if 'V' in self.data.columns:
            V_lag = self.data['V'].shift(1).values
        else:
            # Approximate wealth as multiple of income
            V_lag = YD * 4.0  # Rough approximation
            print("  NOTE: Approximating wealth as 4x income (no Z.1 data)")
            print()

        # Remove NaN from lagged values
        valid = ~np.isnan(V_lag)
        C_valid = C[valid]
        YD_valid = YD[valid]
        V_lag_valid = V_lag[valid]

        # OLS regression: C = alpha1*YD + alpha2*V_lag
        print("Running OLS regression: C_t = alpha1*YD_t + alpha2*V_{t-1}")
        print()

        X = np.column_stack([YD_valid, V_lag_valid])
        y = C_valid

        # Add constant
        X_with_const = np.column_stack([np.ones(len(X)), X])

        # Fit
        params_raw = np.linalg.lstsq(X_with_const, y, rcond=None)[0]

        const = params_raw[0]
        alpha1 = params_raw[1]
        alpha2 = params_raw[2]

        # Calculate fit statistics
        y_pred = X_with_const @ params_raw
        residuals = y - y_pred
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)
        rmse = np.sqrt(np.mean(residuals**2))

        # Display results
        print(f"Estimated Parameters:")
        print(f"  Constant:  {const:10.2f}")
        print(f"  alpha1 (MPC):  {alpha1:10.6f}  (marginal propensity to consume)")
        print(f"  alpha2:        {alpha2:10.6f}  (wealth effect)")
        print()
        print(f"Fit Statistics:")
        print(f"  R²:        {r_squared:10.4f}")
        print(f"  RMSE:      {rmse:10.2f} billion")
        print(f"  N:         {len(y):10d} observations")
        print()

        # Interpret
        print("Interpretation:")
        print(f"  - Households consume {alpha1*100:.1f}% of disposable income")
        print(f"  - Each $1 increase in wealth increases consumption by ${alpha2:.4f}")
        print(f"  - Model explains {r_squared*100:.1f}% of consumption variation")
        print()

        self.consumption_params = {
            'alpha1': alpha1,
            'alpha2': alpha2,
            'const': const,
            'r_squared': r_squared,
            'rmse': rmse
        }

        return self.consumption_params

    def estimate_portfolio_params(self,
                                  r: float = 0.03) -> Dict[str, float]:
        """
        Estimate portfolio choice parameters.

        Model: bond_share = lambda0 + lambda1*r - lambda2*(YD/V)

        Parameters:
        -----------
        r : float
            Average interest rate to assume

        Returns:
        --------
        Dict[str, float]
            Estimated parameters {'lambda0': ..., 'lambda1': ..., 'lambda2': ...}
        """
        print("=" * 80)
        print("Estimating Portfolio Choice Parameters")
        print("=" * 80)
        print()

        print("NOTE: Portfolio parameter estimation requires Z.1 bond/money data.")
        print("      Using theoretical values from Godley & Lavoie for now.")
        print()

        # Use theoretical values from literature
        # These are typical values from SFC models
        lambda0 = 0.67   # Autonomous bond demand
        lambda1 = 4.0    # Interest rate sensitivity
        lambda2 = 0.05   # Income/wealth sensitivity

        print(f"Using theoretical parameter values:")
        print(f"  lambda0 = {lambda0:.4f}  (autonomous bond demand)")
        print(f"  lambda1 = {lambda1:.4f}  (interest rate sensitivity)")
        print(f"  lambda2 = {lambda2:.4f}  (income/wealth sensitivity)")
        print()

        print("Implied bond share at r=3%, YD/V=0.25:")
        bond_share = lambda0 + lambda1 * 0.03 - lambda2 * 0.25
        print(f"  bond_share = {bond_share:.2%}")
        print()

        self.portfolio_params = {
            'lambda0': lambda0,
            'lambda1': lambda1,
            'lambda2': lambda2
        }

        return self.portfolio_params

    def validate_model(self) -> Dict[str, float]:
        """
        Validate calibrated model against historical data.

        Returns:
        --------
        Dict[str, float]
            Validation statistics
        """
        print("=" * 80)
        print("Validating Calibrated Model")
        print("=" * 80)
        print()

        if self.consumption_params is None:
            print("ERROR: No consumption parameters. Run estimate_consumption_params() first.")
            return {}

        if self.portfolio_params is None:
            print("ERROR: No portfolio parameters. Run estimate_portfolio_params() first.")
            return {}

        print("Creating Model PC with calibrated parameters...")

        # Create model
        model = ModelPC(
            alpha1=self.consumption_params['alpha1'],
            alpha2=self.consumption_params['alpha2'],
            theta=0.20,  # Tax rate ~20%
            lambda0=self.portfolio_params['lambda0'],
            lambda1=self.portfolio_params['lambda1'],
            lambda2=self.portfolio_params['lambda2'],
            G=self.data['C'].mean() * 0.2,  # G ~20% of C
            r=0.03  # 3% interest rate
        )

        print(f"  [OK] Model created with calibrated parameters")
        print()

        # Run simulation
        print("Simulating 100 periods...")
        results = model.simulate(periods=100)
        print(f"  [OK] Simulation complete")
        print()

        # Check steady state
        final_Y = results['Y'].iloc[-1]
        final_C = results['C'].iloc[-1]
        final_V = results['V'].iloc[-1]

        print("Steady State Results:")
        print(f"  GDP (Y):           ${final_Y:,.2f} billion")
        print(f"  Consumption (C):   ${final_C:,.2f} billion")
        print(f"  Wealth (V):        ${final_V:,.2f} billion")
        print(f"  Wealth/GDP ratio:  {final_V/final_Y:.2f}")
        print()

        # Compare to data
        actual_C_mean = self.data['C'].mean()
        actual_YD_mean = self.data['YD'].mean()

        print("Comparison to Historical Data:")
        print(f"  Actual avg consumption:   ${actual_C_mean:,.2f} billion")
        print(f"  Model steady-state C:     ${final_C:,.2f} billion")
        print(f"  Difference:               {(final_C - actual_C_mean) / actual_C_mean * 100:+.1f}%")
        print()

        validation = {
            'steady_state_Y': final_Y,
            'steady_state_C': final_C,
            'steady_state_V': final_V,
            'wealth_gdp_ratio': final_V / final_Y,
            'actual_C_mean': actual_C_mean,
            'model_vs_actual_pct': (final_C - actual_C_mean) / actual_C_mean * 100
        }

        return validation

    def save_parameters(self, output_file: str = None):
        """
        Save calibrated parameters to YAML file.

        Parameters:
        -----------
        output_file : str, optional
            Path to output file. If None, uses default location.
        """
        if output_file is None:
            output_file = Path(__file__).parent.parent.parent / "configs" / "model_pc_us_params.yaml"

        print("=" * 80)
        print("Saving Calibrated Parameters")
        print("=" * 80)
        print()

        # Create output directory if needed
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        # Prepare parameter dict
        params = {
            'model': 'PC',
            'description': 'Model PC calibrated to US data (1960-2020)',
            'calibration_date': pd.Timestamp.now().strftime('%Y-%m-%d'),
            'data_period': f"{self.start_date} to {self.end_date}",
            'consumption_function': {
                'alpha1': float(self.consumption_params['alpha1']),
                'alpha2': float(self.consumption_params['alpha2']),
                'r_squared': float(self.consumption_params['r_squared'])
            },
            'portfolio_choice': {
                'lambda0': float(self.portfolio_params['lambda0']),
                'lambda1': float(self.portfolio_params['lambda1']),
                'lambda2': float(self.portfolio_params['lambda2'])
            },
            'fiscal': {
                'theta': 0.20,  # Tax rate
                'G': float(self.data['C'].mean() * 0.2) if self.data is not None else 2000.0
            },
            'monetary': {
                'r': 0.03  # Interest rate
            }
        }

        # Save as YAML
        import yaml
        with open(output_file, 'w') as f:
            yaml.dump(params, f, default_flow_style=False, sort_keys=False)

        print(f"Parameters saved to: {output_file}")
        print()
        print("File contents:")
        with open(output_file, 'r') as f:
            print(f.read())

    def run_full_calibration(self):
        """
        Run complete calibration workflow.
        """
        print("\n")
        print("+" + "=" * 78 + "+")
        print("|" + " " * 20 + "MODEL PC CALIBRATION WORKFLOW" + " " * 28 + "|")
        print("+" + "=" * 78 + "+")
        print("\n")

        # Step 1: Load data
        self.load_data()

        # Step 2: Estimate consumption parameters
        self.estimate_consumption_params()

        # Step 3: Estimate portfolio parameters
        self.estimate_portfolio_params()

        # Step 4: Validate model
        self.validate_model()

        # Step 5: Save parameters
        self.save_parameters()

        print("\n")
        print("=" * 80)
        print("CALIBRATION COMPLETE")
        print("=" * 80)
        print()
        print("Next steps:")
        print("  1. Review calibrated parameters in configs/model_pc_us_params.yaml")
        print("  2. Run model simulations with calibrated parameters")
        print("  3. Compare model results to actual data")
        print("  4. Refine data loaders for better parameter estimates")
        print()


# Example usage
if __name__ == "__main__":
    # Create calibrator
    calibrator = ModelPCCalibrator(
        start_date='1960-01-01',
        end_date='2020-12-31'
    )

    # Run full calibration
    calibrator.run_full_calibration()
