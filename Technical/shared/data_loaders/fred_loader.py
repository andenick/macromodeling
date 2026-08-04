"""
FRED Data Loader
==================

Pull macroeconomic time series directly from FRED via fredapi.
Stores locally in a project cache directory: $DATA_ROOT/FRED if DATA_ROOT is
set (see .env.example), otherwise the repo-relative Inputs/FRED/.

Covers 1947Q1-present for most series. Full interest rate coverage from 1954Q3.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import warnings
import os

FRED_SERIES = {
    'GDPC1': {'desc': 'Real GDP', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions_2017'},
    'GDP': {'desc': 'Nominal GDP', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions'},
    'PCECC96': {'desc': 'Real consumption', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions_2017'},
    'GPDIC1': {'desc': 'Real investment', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions_2017'},
    'GCEC1': {'desc': 'Real govt spending', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions_2017'},
    'UNRATE': {'desc': 'Unemployment rate', 'freq': 'M', 'start': '1948-01-01', 'units': 'percent'},
    'PAYEMS': {'desc': 'Total nonfarm payrolls', 'freq': 'M', 'start': '1939-01-01', 'units': 'thousands'},
    'CPIAUCSL': {'desc': 'CPI-U', 'freq': 'M', 'start': '1947-01-01', 'units': 'index'},
    'GDPDEF': {'desc': 'GDP deflator', 'freq': 'Q', 'start': '1947-01-01', 'units': 'index'},
    'FEDFUNDS': {'desc': 'Federal funds rate', 'freq': 'M', 'start': '1954-07-01', 'units': 'percent'},
    'GS10': {'desc': '10-year Treasury', 'freq': 'M', 'start': '1953-04-01', 'units': 'percent'},
    'TB3MS': {'desc': '3-month T-bill', 'freq': 'M', 'start': '1934-01-01', 'units': 'percent'},
    'W270RE1A156NBEA': {'desc': 'Labor share', 'freq': 'A', 'start': '1929-01-01', 'units': 'percent'},
    'CP': {'desc': 'Corporate profits', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions'},
    'M2SL': {'desc': 'M2 money stock', 'freq': 'M', 'start': '1959-01-01', 'units': 'billions'},
    'GFDEBTN': {'desc': 'Federal debt', 'freq': 'Q', 'start': '1966-01-01', 'units': 'millions'},
    'NETEXP': {'desc': 'Net exports', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions'},
    'A939RC0Q052SBEA': {'desc': 'Govt current expenditures', 'freq': 'Q', 'start': '1947-01-01', 'units': 'billions'},
    'PSAVERT': {'desc': 'Personal saving rate', 'freq': 'M', 'start': '1959-01-01', 'units': 'percent'},
}


class FREDLoader:
    """Load macro data from FRED. Caches locally."""

    def __init__(self, api_key: Optional[str] = None, cache_dir: Optional[str] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else self.default_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._fred = None
        self._api_key = api_key
        if api_key is None:
            self._api_key = self._resolve_api_key()

    @staticmethod
    def default_cache_dir() -> Path:
        """Where cached FRED CSVs live when no cache_dir is passed.

        $DATA_ROOT/FRED if DATA_ROOT is set (the convention shared with
        alfred_loader and z1_loader), else the repo-relative Inputs/FRED.
        """
        root = os.environ.get('DATA_ROOT')
        if root:
            return Path(root) / 'FRED'
        return Path(__file__).parents[3] / 'Inputs' / 'FRED'

    @staticmethod
    def _resolve_api_key() -> Optional[str]:
        """Resolve FRED API key from environment or a local secrets file.

        Resolution order:
        1. ``FRED_API_KEY`` environment variable (e.g. from a local ``.env``).
        2. An optional key-store ``.env`` pointed at by the ``DATA_KEYS``
           environment variable, parsed for a ``FRED_API_KEY=`` line.
        3. ``Technical/.secrets/fred_api_key.txt``.
        """
        key = os.environ.get('FRED_API_KEY')
        if key and key != 'YOUR_FRED_API_KEY':
            return key

        data_keys = os.environ.get('DATA_KEYS')
        if data_keys:
            keys_path = Path(data_keys)
            if keys_path.exists():
                for line in keys_path.read_text().splitlines():
                    line = line.strip()
                    if line.startswith('FRED_API_KEY') and '=' in line:
                        val = line.split('=', 1)[1].strip().strip("'\"")
                        if val and val != 'YOUR_FRED_API_KEY':
                            return val

        secrets_path = Path(__file__).parents[2] / '.secrets' / 'fred_api_key.txt'
        if secrets_path.exists():
            return secrets_path.read_text().strip()
        return None

    def _get_fred(self):
        if self._fred is None:
            if self._api_key is None:
                raise RuntimeError(
                    "No FRED API key. Set FRED_API_KEY env var or create "
                    "Technical/.secrets/fred_api_key.txt"
                )
            from fredapi import Fred
            self._fred = Fred(api_key=self._api_key)
        return self._fred

    def fetch_series(self, series_id: str, start: Optional[str] = None,
                     end: Optional[str] = None, use_cache: bool = True) -> pd.Series:
        """Fetch a single series. Uses local cache if available."""
        cache_file = self.cache_dir / f'{series_id}.csv'

        if use_cache and cache_file.exists():
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            s = df.iloc[:, 0]
            s.name = series_id
            if start:
                s = s[s.index >= pd.Timestamp(start)]
            if end:
                s = s[s.index <= pd.Timestamp(end)]
            return s

        fred = self._get_fred()
        meta = FRED_SERIES.get(series_id, {})
        obs_start = start or meta.get('start', '1947-01-01')
        s = fred.get_series(series_id, observation_start=obs_start,
                           observation_end=end)
        s.name = series_id

        # Cache
        s.to_frame().to_csv(cache_file)
        return s

    def fetch_all(self, series_ids: Optional[List[str]] = None,
                  start: Optional[str] = None, end: Optional[str] = None,
                  freq: str = 'Q') -> pd.DataFrame:
        """Fetch multiple series, align to common frequency."""
        if series_ids is None:
            series_ids = [sid for sid, meta in FRED_SERIES.items() if meta['freq'] == freq]

        frames = {}
        for sid in series_ids:
            try:
                s = self.fetch_series(sid, start, end)
                if freq == 'Q' and FRED_SERIES.get(sid, {}).get('freq') == 'M':
                    s = s.resample('QE').mean()
                elif freq == 'A' and FRED_SERIES.get(sid, {}).get('freq') != 'A':
                    s = s.resample('YE').mean()
                frames[sid] = s
            except Exception as e:
                warnings.warn(f"Failed to fetch {sid}: {e}")

        if frames:
            return pd.DataFrame(frames)
        return pd.DataFrame()

    def load_cached(self, series_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Load only from cache, no API calls."""
        if series_ids is None:
            series_ids = [f.stem for f in self.cache_dir.glob('*.csv')]

        frames = {}
        for sid in series_ids:
            cache_file = self.cache_dir / f'{sid}.csv'
            if cache_file.exists():
                df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                frames[sid] = df.iloc[:, 0]
        return pd.DataFrame(frames) if frames else pd.DataFrame()

    def compute_ratios(self, data: Optional[pd.DataFrame] = None,
                       start: str = '1947-01-01', end: str = '2024-12-31') -> Dict[str, float]:
        """Compute standard calibration ratios from FRED data."""
        if data is None:
            data = self.load_cached()
        if data.empty:
            return self._synthetic_ratios()

        d = data[start:end] if len(data) > 0 else data
        ratios = {}

        if 'PCECC96' in d.columns and 'GDPC1' in d.columns:
            ratios['C_Y'] = (d['PCECC96'] / d['GDPC1']).mean()
        if 'GPDIC1' in d.columns and 'GDPC1' in d.columns:
            ratios['I_Y'] = (d['GPDIC1'] / d['GDPC1']).mean()
        if 'GCEC1' in d.columns and 'GDPC1' in d.columns:
            ratios['G_Y'] = (d['GCEC1'] / d['GDPC1']).mean()
        if 'UNRATE' in d.columns:
            ratios['unemployment'] = d['UNRATE'].mean() / 100
        if 'CPIAUCSL' in d.columns:
            ratios['inflation'] = d['CPIAUCSL'].pct_change(4).mean()
        if 'FEDFUNDS' in d.columns:
            ratios['fed_funds'] = d['FEDFUNDS'].mean() / 100
        if 'W270RE1A156NBEA' in d.columns:
            ratios['labor_share'] = d['W270RE1A156NBEA'].mean() / 100
        if 'PSAVERT' in d.columns:
            ratios['saving_rate'] = d['PSAVERT'].mean() / 100
        if 'GDPC1' in d.columns:
            ratios['avg_growth'] = d['GDPC1'].pct_change(4).mean()

        return ratios

    def _synthetic_ratios(self) -> Dict[str, float]:
        """US post-WWII average ratios when FRED data unavailable."""
        return {
            'C_Y': 0.68, 'I_Y': 0.18, 'G_Y': 0.20,
            'unemployment': 0.055, 'inflation': 0.03,
            'fed_funds': 0.045, 'labor_share': 0.63,
            'saving_rate': 0.07, 'avg_growth': 0.03,
        }

    def period_targets(self, start: str, end: str) -> Dict[str, float]:
        """Compute calibration targets for a specific historical period."""
        data = self.load_cached()
        if data.empty:
            return self._synthetic_ratios()
        return self.compute_ratios(data, start, end)

    def available_series(self) -> pd.DataFrame:
        """List all available FRED series with metadata."""
        rows = []
        for sid, meta in FRED_SERIES.items():
            cached = (self.cache_dir / f'{sid}.csv').exists()
            rows.append({'series_id': sid, 'description': meta['desc'],
                        'frequency': meta['freq'], 'start': meta['start'],
                        'cached': cached})
        return pd.DataFrame(rows)
