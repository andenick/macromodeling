"""
Z.1 Financial Accounts Data Loader
===================================

Load and process Federal Reserve Z.1 Financial Accounts data.

The Z.1 release (Financial Accounts of the United States) provides comprehensive data on:
- Sectoral balance sheets (assets and liabilities)
- Transaction flows (sources and uses of funds)
- Integrated macroeconomic accounts (NIPA + Z.1 integration)

Data location: set the DATA_ROOT environment variable, or place CSVs under
Inputs/Data/ConsumerFinance/Z1/csv/ in the project tree.

MacroModeling Project
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings


class Z1Loader:
    """
    Loader for Federal Reserve Z.1 Financial Accounts data.

    Attributes:
    -----------
    data_dir : Path
        Directory containing Z.1 CSV files
    metadata : Dict
        Metadata about the Z.1 release

    Methods:
    --------
    list_tables : List all available Z.1 tables
    load_table : Load a specific Z.1 table
    load_household_balance_sheet : Load household balance sheet (B.101)
    load_all_sectors_balance_sheet : Load all sectors balance sheet (B.100)
    load_integrated_accounts : Load integrated macroeconomic accounts (S.3.a)

    Example:
    --------
    >>> loader = Z1Loader()
    >>> household_bs = loader.load_household_balance_sheet()
    >>> print(household_bs.head())
    """

    def __init__(
        self,
        data_dir: Optional[str] = None
    ):
        """
        Initialize Z.1 data loader.

        Parameters:
        -----------
        data_dir : str, optional
            Path to Z.1 CSV files. If None, uses the DATA_ROOT environment
            variable (DATA_ROOT/ConsumerFinance/Z1/csv) or the repo-relative
            Inputs/Data/ConsumerFinance/Z1/csv.
        """
        if data_dir is None:
            root = os.environ.get("DATA_ROOT")
            if root:
                data_dir = str(Path(root) / "ConsumerFinance" / "Z1" / "csv")
            else:
                data_dir = str(Path(__file__).parents[3] / "Inputs" / "Data" / "ConsumerFinance" / "Z1" / "csv")

        # Handle MINGW/Git Bash paths on Windows
        import platform
        if platform.system() == 'Windows' and data_dir.startswith('/'):
            # Convert /d/path to D:/path for Windows Path objects
            if len(data_dir) > 2 and data_dir[2] == '/':
                drive_letter = data_dir[1].upper()
                data_dir = f"{drive_letter}:{data_dir[2:]}"

        self.data_dir = Path(data_dir)

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Z.1 data directory not found: {self.data_dir}\n"
                f"Set the DATA_ROOT environment variable or place data in Inputs/Data/ConsumerFinance/Z1/csv."
            )

        self.metadata = {
            'source': 'Federal Reserve Board',
            'release': 'Financial Accounts of the United States (Z.1)',
            'frequency': 'Quarterly',
            'coverage_annual': '1945-present',
            'coverage_quarterly': '1952-present',
            'url': 'https://www.federalreserve.gov/releases/z1/',
            'data_dir': str(self.data_dir)
        }

    def list_tables(self) -> List[str]:
        """
        List all available Z.1 tables.

        Returns:
        --------
        List[str]
            List of table codes (e.g., 'B.101', 'F.100', etc.)
        """
        csv_files = list(self.data_dir.glob("*.csv"))

        # Extract table codes from filenames
        tables = []
        for file in csv_files:
            # Remove .csv extension and convert underscores to periods
            table_code = file.stem.replace('_', '.')
            tables.append(table_code)

        return sorted(tables)

    def _find_table_file(self, table_code: str) -> Optional[Path]:
        """
        Find CSV file for a given table code.

        Parameters:
        -----------
        table_code : str
            Table code (e.g., 'B.101')

        Returns:
        --------
        Path or None
            Path to CSV file, or None if not found
        """
        # Try various filename formats
        patterns = [
            f"{table_code}.csv",
            f"{table_code.replace('.', '_')}.csv",
            f"{table_code.lower()}.csv",
            f"{table_code.lower().replace('.', '_')}.csv"
        ]

        for pattern in patterns:
            matches = list(self.data_dir.glob(pattern))
            if matches:
                return matches[0]

        return None

    def load_table(
        self,
        table_code: str,
        parse_dates: bool = True,
        clean_names: bool = True
    ) -> pd.DataFrame:
        """
        Load a specific Z.1 table.

        Parameters:
        -----------
        table_code : str
            Table code (e.g., 'B.101', 'F.100')
        parse_dates : bool
            Parse date column
        clean_names : bool
            Clean column names

        Returns:
        --------
        pd.DataFrame
            Z.1 table data

        Example:
        --------
        >>> loader = Z1Loader()
        >>> b101 = loader.load_table('B.101')
        """
        # Find file
        file_path = self._find_table_file(table_code)

        if file_path is None:
            available = self.list_tables()
            raise FileNotFoundError(
                f"Table '{table_code}' not found in {self.data_dir}\n"
                f"Available tables: {', '.join(available[:10])}..."
            )

        # Z.1 files typically have header rows - try to auto-detect
        try:
            # Try reading with default settings first
            df = pd.read_csv(file_path)

            # Check if first few rows look like headers
            if df.iloc[0].isna().sum() > len(df.columns) / 2:
                # Probably has header rows, skip them
                df = pd.read_csv(file_path, skiprows=5)

        except Exception as e:
            # If that fails, try with skiprows
            try:
                df = pd.read_csv(file_path, skiprows=5)
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to load {table_code} from {file_path}: {str(e2)}"
                )

        # Clean column names
        if clean_names:
            df.columns = df.columns.str.strip()
            df.columns = df.columns.str.replace(' ', '_')
            df.columns = df.columns.str.lower()

        # Parse dates if requested
        if parse_dates and len(df.columns) > 0:
            # First column is typically date
            date_col = df.columns[0]
            try:
                df[date_col] = pd.to_datetime(df[date_col])
                df = df.set_index(date_col)
            except:
                # If date parsing fails, leave as is
                pass

        return df

    def load_household_balance_sheet(self) -> pd.DataFrame:
        """
        Load household balance sheet (Table B.101).

        Returns:
        --------
        pd.DataFrame
            Household assets, liabilities, and net worth

        Key series:
        -----------
        - Total assets (financial + nonfinancial)
        - Real estate
        - Financial assets (deposits, equities, bonds, pensions)
        - Liabilities (mortgages, consumer credit)
        - Net worth
        """
        return self.load_table('B.101')

    def load_all_sectors_balance_sheet(self) -> pd.DataFrame:
        """
        Load all sectors balance sheet (Table B.100).

        Returns:
        --------
        pd.DataFrame
            Balance sheets for all institutional sectors
        """
        return self.load_table('B.100')

    def load_household_transactions(self) -> pd.DataFrame:
        """
        Load household transaction flows (Table F.101).

        Returns:
        --------
        pd.DataFrame
            Household quarterly flow of funds
        """
        return self.load_table('F.101')

    def load_integrated_accounts(self) -> pd.DataFrame:
        """
        Load integrated macroeconomic accounts (Table S.3.a).

        This table integrates NIPA (production, income, saving) with
        Z.1 (capital formation, net worth) on a sector-by-sector basis.

        Returns:
        --------
        pd.DataFrame
            Integrated accounts linking NIPA and Z.1
        """
        # Try different possible filenames
        for code in ['S.3.a', 's3_a', 's3a']:
            try:
                return self.load_table(code)
            except FileNotFoundError:
                continue

        raise FileNotFoundError(
            "Integrated accounts table (S.3.a) not found. "
            "Check Z.1 data directory."
        )

    def get_household_series(
        self,
        series_list: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Extract specific series from household balance sheet.

        Parameters:
        -----------
        series_list : List[str], optional
            List of series names to extract. If None, returns all.

        Returns:
        --------
        pd.DataFrame
            Selected household series

        Example:
        --------
        >>> loader = Z1Loader()
        >>> series = ['total_assets', 'total_liabilities', 'net_worth']
        >>> df = loader.get_household_series(series)
        """
        hh_bs = self.load_household_balance_sheet()

        if series_list is None:
            return hh_bs

        # Find columns matching requested series
        selected = []
        for series in series_list:
            # Try exact match
            if series in hh_bs.columns:
                selected.append(series)
            else:
                # Try fuzzy match
                matches = [col for col in hh_bs.columns if series.lower() in col.lower()]
                if matches:
                    selected.extend(matches)
                else:
                    warnings.warn(f"Series '{series}' not found in household balance sheet")

        if not selected:
            warnings.warn("No matching series found")
            return pd.DataFrame()

        return hh_bs[selected]

    def get_sectoral_balances(self) -> pd.DataFrame:
        """
        Calculate sectoral financial balances from Z.1 data.

        Financial balance = Saving - Investment = Net lending/borrowing

        Returns:
        --------
        pd.DataFrame
            Financial balances for major sectors
        """
        # This would require loading multiple tables and doing calculations
        # Placeholder for now - would need integrated accounts
        warnings.warn(
            "get_sectoral_balances() not yet fully implemented. "
            "Requires integrated accounts processing."
        )
        return pd.DataFrame()

    def convert_to_real(
        self,
        data: pd.DataFrame,
        deflator: pd.Series,
        base_year: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Convert nominal values to real (constant prices).

        Parameters:
        -----------
        data : pd.DataFrame
            Nominal data to convert
        deflator : pd.Series
            Price deflator (e.g., PCE price index)
        base_year : int, optional
            Base year for real values

        Returns:
        --------
        pd.DataFrame
            Real (constant price) data
        """
        # Align deflator with data
        deflator_aligned = deflator.reindex(data.index)

        # Normalize to base year if specified
        if base_year is not None:
            base_value = deflator_aligned.loc[deflator_aligned.index.year == base_year].mean()
            deflator_aligned = deflator_aligned / base_value

        # Convert to real
        real_data = data.div(deflator_aligned, axis=0)

        return real_data

    def get_calibration_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Get key household series for Model PC calibration.

        Extracts net worth, financial assets, and portfolio components
        needed to calibrate consumption and portfolio choice parameters.

        Parameters:
        -----------
        start_date : str, optional
            Start date (e.g., '1952-01-01')
        end_date : str, optional
            End date (e.g., '2024-12-31')

        Returns:
        --------
        pd.DataFrame
            DataFrame with calibration variables:
            - net_worth: Household net worth (FL152090005.Q)
            - financial_assets: Total financial assets (FL154090005.Q)
            - total_assets: Total assets (FL152000005.Q)

        Example:
        --------
        >>> loader = Z1Loader()
        >>> calib_data = loader.get_calibration_data(start_date='2000-01-01')
        """
        # Load household balance sheet
        hh_bs = self.load_table('b101')

        # Key series for calibration (Z.1 codes)
        # FL = Flow of Funds, LM = Level (market value), FA = Flow (annual)
        # 15 = Household sector
        series_mapping = {
            'total_assets': 'fl152000005.q',          # Total assets
            'financial_assets': 'fl154090005.q',      # Total financial assets
            'net_worth': 'fl152090005.q',             # Net worth
        }

        # Extract and rename series
        calib_df = pd.DataFrame(index=hh_bs.index)

        for var_name, series_code in series_mapping.items():
            if series_code in hh_bs.columns:
                calib_df[var_name] = hh_bs[series_code]
            else:
                warnings.warn(f"Series {series_code} ({var_name}) not found in B.101")
                calib_df[var_name] = np.nan

        # Ensure index is datetime
        if not isinstance(calib_df.index, pd.DatetimeIndex):
            if 'date' in hh_bs.columns:
                calib_df.index = pd.to_datetime(hh_bs['date'])
            else:
                warnings.warn("Could not parse date index for calibration data")

        # Filter by date range
        if start_date is not None and isinstance(calib_df.index, pd.DatetimeIndex):
            calib_df = calib_df[calib_df.index >= pd.to_datetime(start_date)]
        if end_date is not None and isinstance(calib_df.index, pd.DatetimeIndex):
            calib_df = calib_df[calib_df.index <= pd.to_datetime(end_date)]

        # Convert from millions to billions for consistency with FRED data
        calib_df = calib_df / 1000.0

        return calib_df

    def get_portfolio_data(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Get household portfolio composition for calibration.

        Extracts money holdings, bond holdings, and other assets
        for estimating portfolio choice parameters.

        Parameters:
        -----------
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.DataFrame
            DataFrame with portfolio variables

        Notes:
        ------
        For Model PC calibration, we need:
        - Money (H_h): Currency + checkable deposits
        - Bonds (B_h): Treasury securities + corporate bonds
        - Total wealth (V): Net worth

        This is a simplified version. Full implementation would require
        identifying exact Z.1 series codes for each component.
        """
        # Get net worth for total wealth
        calib_data = self.get_calibration_data(start_date, end_date)

        # For now, return wealth as a starting point
        # TODO: Add specific money and bond series when codes are identified
        portfolio_df = pd.DataFrame(index=calib_data.index)
        portfolio_df['wealth'] = calib_data['net_worth']

        warnings.warn(
            "get_portfolio_data() currently returns only total wealth. "
            "Money and bond series need to be added with specific Z.1 codes."
        )

        return portfolio_df

    def summary(self) -> str:
        """
        Get summary information about Z.1 data.

        Returns:
        --------
        str
            Summary string
        """
        tables = self.list_tables()

        summary = f"""
Z.1 Financial Accounts Data Loader
===================================

Data Directory: {self.data_dir}
Source: {self.metadata['source']}
Release: {self.metadata['release']}

Coverage:
  Annual: {self.metadata['coverage_annual']}
  Quarterly: {self.metadata['coverage_quarterly']}

Available Tables: {len(tables)}
  (e.g., {', '.join(tables[:5])}...)

Key Tables:
  B.101 - Household balance sheet
  B.100 - All sectors balance sheet
  F.101 - Household transactions
  S.3.a - Integrated accounts

Calibration Methods:
  get_calibration_data() - Net worth, assets for Model PC
  get_portfolio_data() - Portfolio composition (future)

URL: {self.metadata['url']}
        """
        return summary


# Example usage and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Z.1 Data Loader - Testing")
    print("=" * 80)
    print()

    try:
        # Create loader
        loader = Z1Loader()

        print(loader.summary())
        print()

        # List available tables
        print("Listing first 20 available tables:")
        tables = loader.list_tables()
        for i, table in enumerate(tables[:20], 1):
            print(f"  {i:2d}. {table}")
        print(f"  ... ({len(tables)} total)")
        print()

        # Try loading household balance sheet
        print("Loading household balance sheet (B.101)...")
        try:
            hh_bs = loader.load_household_balance_sheet()
            print(f"  Success! Shape: {hh_bs.shape}")
            print(f"  Columns (first 5): {list(hh_bs.columns)[:5]}")
            print()
        except Exception as e:
            print(f"  Error: {e}")
            print()

        print("=" * 80)
        print("Z.1 Data Loader test complete!")
        print("=" * 80)

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nThe Z.1 data directory was not found.")
        print("This is expected if the data directory is not present locally.")
