"""
ALFRED/FRED Economic Data Loader
=================================

Load and process economic data from the ALFRED (Archival FRED) database.

ALFRED provides historical vintage data from the Federal Reserve Economic Data (FRED).
Each vintage represents the data as it was known at a specific point in time.

Data location: set the DATA_ROOT environment variable, or place CSVs under
Inputs/Data/ALFRED/ in the project tree.

Key series available:
- DSPI: Disposable Personal Income
- PCEC: Personal Consumption Expenditures
- GDP: Gross Domestic Product
- GDPC1: Real Gross Domestic Product
- GCE: Government Consumption Expenditures

MacroModeling Project
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
import warnings


class ALFREDLoader:
    """
    Loader for ALFRED (Archival FRED) economic data.

    ALFRED provides vintaged time series data - historical snapshots of data
    as it existed at different points in time. This is crucial for real-time
    analysis and understanding data revisions.

    Attributes:
    -----------
    data_dir : Path
        Directory containing ALFRED CSV files
    metadata : Dict
        Metadata about the ALFRED data source

    Methods:
    --------
    load_series : Load a specific economic series
    load_consumption : Load personal consumption expenditures (PCEC)
    load_disposable_income : Load disposable personal income (DSPI)
    load_gdp : Load GDP
    get_latest_vintage : Get most recent vintage for a series

    Example:
    --------
    >>> loader = ALFREDLoader()
    >>> consumption = loader.load_consumption(vintage='latest')
    >>> income = loader.load_disposable_income(vintage='latest')
    >>> print(consumption.head())
    """

    def __init__(
        self,
        data_dir: Optional[str] = None
    ):
        """
        Initialize ALFRED data loader.

        Parameters:
        -----------
        data_dir : str, optional
            Path to ALFRED CSV files. If None, uses the DATA_ROOT environment
            variable (DATA_ROOT/ALFRED) or the repo-relative Inputs/Data/ALFRED.
        """
        if data_dir is None:
            root = os.environ.get("DATA_ROOT")
            if root:
                data_dir = str(Path(root) / "ALFRED")
            else:
                data_dir = str(Path(__file__).parents[3] / "Inputs" / "Data" / "ALFRED")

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
                f"ALFRED data directory not found: {self.data_dir}\n"
                f"Set the DATA_ROOT environment variable or place data in Inputs/Data/ALFRED."
            )

        self.metadata = {
            'source': 'Federal Reserve Bank of St. Louis',
            'database': 'ALFRED (Archival FRED)',
            'url': 'https://alfred.stlouisfed.org/',
            'description': 'Archival Federal Reserve Economic Data with vintages',
            'data_dir': str(self.data_dir)
        }

        # Map series IDs to their source files
        self._series_files = {
            'DSPI': 'alfred_income_spending_20251002_1338.csv',
            'PI': 'alfred_income_spending_20251002_1338.csv',
            'PSAVERT': 'alfred_income_spending_20251002_1338.csv',
            'PCEC': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'GDP': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'GDPC1': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'GCE': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'GPDI': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'NETEXP': 'alfred_gdp_national_accounts_20251002_1307.csv',
            'UNRATE': 'alfred_master_historical_20251002_1344.csv'
        }

    def _find_file_for_series(self, series_id: str) -> Optional[Path]:
        """
        Find the ALFRED file containing a specific series.

        Parameters:
        -----------
        series_id : str
            FRED series ID (e.g., 'DSPI', 'PCEC')

        Returns:
        --------
        Path or None
            Path to file containing the series
        """
        # Check if we have a known mapping
        if series_id in self._series_files:
            file_path = self.data_dir / self._series_files[series_id]
            if file_path.exists():
                return file_path

        # Otherwise search all CSV files
        warnings.warn(
            f"Series '{series_id}' not in known mappings. "
            f"Searching all ALFRED files (may be slow)..."
        )

        for csv_file in self.data_dir.glob("*.csv"):
            try:
                # Quick check if series is in file
                df = pd.read_csv(csv_file, nrows=1000)
                if 'series_id' in df.columns and series_id in df['series_id'].values:
                    # Update our mapping for future
                    self._series_files[series_id] = csv_file.name
                    return csv_file
            except:
                continue

        return None

    def load_series(
        self,
        series_id: str,
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load a specific economic time series from ALFRED.

        Parameters:
        -----------
        series_id : str
            FRED series ID (e.g., 'DSPI', 'PCEC', 'GDP')
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use:
            - 'latest': Most recent vintage
            - 'first': First available vintage
            - pd.Timestamp: Specific vintage date
        start_date : str, optional
            Start date for data (e.g., '1960-01-01')
        end_date : str, optional
            End date for data (e.g., '2020-12-31')

        Returns:
        --------
        pd.Series
            Time series data with date index

        Example:
        --------
        >>> loader = ALFREDLoader()
        >>> dspi = loader.load_series('DSPI', vintage='latest', start_date='2000-01-01')
        """
        # Find file containing this series
        file_path = self._find_file_for_series(series_id)

        if file_path is None:
            raise ValueError(
                f"Series '{series_id}' not found in ALFRED data.\n"
                f"Known series: {', '.join(self._series_files.keys())}"
            )

        # Load data
        df = pd.read_csv(file_path)

        # Filter to requested series
        df = df[df['series_id'] == series_id].copy()

        if len(df) == 0:
            raise ValueError(f"No data found for series '{series_id}'")

        # Parse dates
        df['date'] = pd.to_datetime(df['date'])
        df['vintage_date'] = pd.to_datetime(df['vintage_date'])

        # Select vintage
        if vintage == 'latest':
            # Use most recent vintage for each date
            df = df.sort_values('vintage_date').groupby('date').tail(1)
        elif vintage == 'first':
            # Use first available vintage for each date
            df = df.sort_values('vintage_date').groupby('date').head(1)
        elif isinstance(vintage, (str, pd.Timestamp)):
            # Use specific vintage date
            vintage_date = pd.to_datetime(vintage)
            df = df[df['vintage_date'] == vintage_date]
            if len(df) == 0:
                raise ValueError(
                    f"No data found for vintage date {vintage_date}. "
                    f"Available vintages: {df['vintage_date'].unique()[:5]}"
                )
        else:
            raise ValueError(
                f"Invalid vintage specification: {vintage}. "
                f"Use 'latest', 'first', or a date."
            )

        # Filter by date range
        if start_date is not None:
            df = df[df['date'] >= pd.to_datetime(start_date)]
        if end_date is not None:
            df = df[df['date'] <= pd.to_datetime(end_date)]

        # Create series
        series = pd.Series(
            df['value'].values,
            index=df['date'].values,
            name=series_id
        )

        # Sort by date
        series = series.sort_index()

        return series

    def load_consumption(
        self,
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load Personal Consumption Expenditures (PCEC).

        Parameters:
        -----------
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.Series
            Personal consumption expenditures (billions of dollars, annual rate)
        """
        return self.load_series('PCEC', vintage, start_date, end_date)

    def load_disposable_income(
        self,
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load Disposable Personal Income (DSPI).

        Parameters:
        -----------
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.Series
            Disposable personal income (billions of dollars, annual rate)
        """
        return self.load_series('DSPI', vintage, start_date, end_date)

    def load_gdp(
        self,
        real: bool = False,
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load Gross Domestic Product.

        Parameters:
        -----------
        real : bool, default=False
            If True, load real GDP (GDPC1). If False, load nominal GDP.
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.Series
            GDP (billions of dollars, annual rate)
        """
        series_id = 'GDPC1' if real else 'GDP'
        return self.load_series(series_id, vintage, start_date, end_date)

    def load_government_spending(
        self,
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.Series:
        """
        Load Government Consumption Expenditures (GCE).

        Parameters:
        -----------
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.Series
            Government consumption expenditures (billions of dollars, annual rate)
        """
        return self.load_series('GCE', vintage, start_date, end_date)

    def load_multiple_series(
        self,
        series_ids: List[str],
        vintage: Union[str, pd.Timestamp] = 'latest',
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load multiple series and combine into DataFrame.

        Parameters:
        -----------
        series_ids : List[str]
            List of FRED series IDs
        vintage : str or pd.Timestamp, default='latest'
            Which vintage to use
        start_date : str, optional
            Start date
        end_date : str, optional
            End date

        Returns:
        --------
        pd.DataFrame
            DataFrame with series as columns

        Example:
        --------
        >>> loader = ALFREDLoader()
        >>> df = loader.load_multiple_series(['DSPI', 'PCEC', 'GDP'])
        """
        series_dict = {}

        for series_id in series_ids:
            try:
                series = self.load_series(series_id, vintage, start_date, end_date)
                series_dict[series_id] = series
            except Exception as e:
                warnings.warn(f"Failed to load series '{series_id}': {e}")

        if not series_dict:
            raise ValueError("No series were successfully loaded")

        # Combine into DataFrame
        df = pd.DataFrame(series_dict)

        return df

    def get_available_vintages(self, series_id: str) -> List[pd.Timestamp]:
        """
        Get list of available vintage dates for a series.

        Parameters:
        -----------
        series_id : str
            FRED series ID

        Returns:
        --------
        List[pd.Timestamp]
            List of vintage dates
        """
        file_path = self._find_file_for_series(series_id)

        if file_path is None:
            raise ValueError(f"Series '{series_id}' not found")

        df = pd.read_csv(file_path)
        df = df[df['series_id'] == series_id]

        vintages = pd.to_datetime(df['vintage_date']).unique()
        vintages = sorted(vintages)

        return vintages

    def summary(self) -> str:
        """
        Get summary information about ALFRED data.

        Returns:
        --------
        str
            Summary string
        """
        summary = f"""
ALFRED Economic Data Loader
============================

Data Directory: {self.data_dir}
Source: {self.metadata['source']}
Database: {self.metadata['database']}

Known Series: {len(self._series_files)}
  Income/Spending: DSPI, PI, PSAVERT
  GDP/National Accounts: PCEC, GDP, GDPC1, GCE, GPDI, NETEXP
  Labor: UNRATE

Features:
  - Vintaged data (historical snapshots)
  - Latest, first, or specific vintage selection
  - Date range filtering
  - Multi-series loading

URL: {self.metadata['url']}
        """
        return summary


# Example usage and testing
if __name__ == "__main__":
    print("=" * 80)
    print("ALFRED Data Loader - Testing")
    print("=" * 80)
    print()

    try:
        # Create loader
        loader = ALFREDLoader()

        print(loader.summary())
        print()

        # Test loading disposable income
        print("Loading Disposable Personal Income (DSPI)...")
        try:
            dspi = loader.load_disposable_income(start_date='2000-01-01')
            print(f"  Success! Shape: {dspi.shape}")
            print(f"  Date range: {dspi.index[0]} to {dspi.index[-1]}")
            print(f"  Latest value: ${dspi.iloc[-1]:.1f} billion")
            print()
        except Exception as e:
            print(f"  Error: {e}")
            print()

        # Test loading consumption
        print("Loading Personal Consumption Expenditures (PCEC)...")
        try:
            pcec = loader.load_consumption(start_date='2000-01-01')
            print(f"  Success! Shape: {pcec.shape}")
            print(f"  Date range: {pcec.index[0]} to {pcec.index[-1]}")
            print(f"  Latest value: ${pcec.iloc[-1]:.1f} billion")
            print()
        except Exception as e:
            print(f"  Error: {e}")
            print()

        # Test loading multiple series
        print("Loading multiple series (DSPI, PCEC, GDP)...")
        try:
            df = loader.load_multiple_series(
                ['DSPI', 'PCEC', 'GDP'],
                start_date='2020-01-01'
            )
            print(f"  Success! Shape: {df.shape}")
            print(f"  Columns: {list(df.columns)}")
            print()
            print("  Latest values:")
            print(df.tail(3))
            print()
        except Exception as e:
            print(f"  Error: {e}")
            print()

        print("=" * 80)
        print("ALFRED Data Loader test complete!")
        print("=" * 80)

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("\nThe ALFRED data directory was not found.")
        print("This is expected if the data directory is not present locally.")
