"""
Historical Validation Engine
===============================

Calibrate models to historical periods and test predictive accuracy.
Rolling calibration reveals structural change. Forecast tests compare
tradition performance across economic eras.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Type
from dataclasses import dataclass
import warnings


@dataclass
class CalibrationTarget:
    """A single calibration target with source attribution."""
    name: str
    value: float
    source: str
    year: Optional[int] = None
    weight: float = 1.0
    tolerance: float = 0.10


HISTORICAL_ERAS = {
    'golden_age': {'start': '1947-01-01', 'end': '1973-12-31',
                   'label': 'Golden Age (1947-73)', 'features': 'High growth, Bretton Woods, low inequality'},
    'stagflation': {'start': '1973-01-01', 'end': '1982-12-31',
                    'label': 'Stagflation (1973-82)', 'features': 'Oil shocks, inflation, unemployment'},
    'great_moderation': {'start': '1983-01-01', 'end': '2007-06-30',
                         'label': 'Great Moderation (1983-2007)', 'features': 'Disinflation, financialization'},
    'gfc': {'start': '2007-07-01', 'end': '2009-06-30',
            'label': 'Global Financial Crisis', 'features': 'Banking crisis, ZLB, deleveraging'},
    'post_gfc': {'start': '2009-07-01', 'end': '2020-02-29',
                 'label': 'Post-GFC (2009-20)', 'features': 'Secular stagnation, QE, low rates'},
    'covid_inflation': {'start': '2020-03-01', 'end': '2024-12-31',
                        'label': 'COVID & Inflation (2020-24)', 'features': 'Pandemic, fiscal stimulus, inflation surge'},
}


class HistoricalCalibrator:
    """Calibrate model parameters to match observed macro ratios."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def compute_targets(self, start: str, end: str) -> List[CalibrationTarget]:
        """Compute calibration targets from data for a given period."""
        d = self.data[start:end].dropna(how='all')
        if d.empty:
            return self._default_targets()

        targets = []

        if 'PCECC96' in d.columns and 'GDPC1' in d.columns:
            targets.append(CalibrationTarget('C_Y', (d['PCECC96'] / d['GDPC1']).mean(), 'FRED', weight=2.0))
        if 'GPDIC1' in d.columns and 'GDPC1' in d.columns:
            targets.append(CalibrationTarget('I_Y', (d['GPDIC1'] / d['GDPC1']).mean(), 'FRED'))
        if 'GCEC1' in d.columns and 'GDPC1' in d.columns:
            targets.append(CalibrationTarget('G_Y', (d['GCEC1'] / d['GDPC1']).mean(), 'FRED'))
        if 'UNRATE' in d.columns:
            targets.append(CalibrationTarget('unemployment', d['UNRATE'].mean() / 100, 'FRED'))
        if 'GDPC1' in d.columns:
            growth = d['GDPC1'].pct_change(4).dropna()
            if len(growth) > 0:
                targets.append(CalibrationTarget('growth', growth.mean(), 'FRED'))
        if 'FEDFUNDS' in d.columns:
            targets.append(CalibrationTarget('interest_rate', d['FEDFUNDS'].mean() / 100, 'FRED'))
        if 'W270RE1A156NBEA' in d.columns:
            targets.append(CalibrationTarget('labor_share', d['W270RE1A156NBEA'].mean() / 100, 'FRED'))

        return targets if targets else self._default_targets()

    def _default_targets(self) -> List[CalibrationTarget]:
        return [
            CalibrationTarget('C_Y', 0.68, 'default', weight=2.0),
            CalibrationTarget('I_Y', 0.18, 'default'),
            CalibrationTarget('G_Y', 0.20, 'default'),
            CalibrationTarget('unemployment', 0.055, 'default'),
            CalibrationTarget('growth', 0.03, 'default'),
            CalibrationTarget('interest_rate', 0.045, 'default'),
            CalibrationTarget('labor_share', 0.63, 'default'),
        ]

    def calibrate_to_era(self, model_class: Type, era_name: str,
                          param_names: List[str], bounds: Dict[str, tuple]) -> Dict:
        """Calibrate a model to a specific historical era."""
        era = HISTORICAL_ERAS.get(era_name)
        if not era:
            raise ValueError(f"Unknown era: {era_name}")

        targets = self.compute_targets(era['start'], era['end'])
        return self._optimize(model_class, targets, param_names, bounds)

    def rolling_calibration(self, model_class: Type, param_names: List[str],
                             bounds: Dict[str, tuple],
                             window_years: int = 10, step_years: int = 5,
                             start: str = '1950-01-01', end: str = '2020-01-01') -> pd.DataFrame:
        """Re-calibrate at regular intervals. Track parameter drift."""
        results = []
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end)
        window = pd.DateOffset(years=window_years)
        step = pd.DateOffset(years=step_years)

        t = start_dt
        while t + window <= end_dt:
            w_start = t.strftime('%Y-%m-%d')
            w_end = (t + window).strftime('%Y-%m-%d')

            try:
                targets = self.compute_targets(w_start, w_end)
                result = self._optimize(model_class, targets, param_names, bounds)
                result['period_start'] = w_start
                result['period_end'] = w_end
                results.append(result)
            except Exception as e:
                results.append({'period_start': w_start, 'period_end': w_end, 'error': str(e)})

            t += step

        return pd.DataFrame(results)

    def _optimize(self, model_class: Type, targets: List[CalibrationTarget],
                   param_names: List[str], bounds: Dict[str, tuple]) -> Dict:
        """Optimize parameters to minimize distance from targets."""
        from scipy.optimize import minimize

        def loss(x):
            params = {name: val for name, val in zip(param_names, x)}
            try:
                model = model_class(**params)
                r = model.solve(periods=100)
                if hasattr(model, 'get_steady_state'):
                    ss = model.get_steady_state()
                else:
                    ss = r.iloc[-1].to_dict()

                # Compute derived ratios from SS if raw variables available
                Y = ss.get('Y', ss.get('y', ss.get('Yk', ss.get('GDP', 0))))
                C = ss.get('C', ss.get('c', ss.get('Ck', 0)))
                I_val = ss.get('I', ss.get('Ik', ss.get('inv', 0)))
                if Y > 0:
                    ss['C_Y'] = C / Y
                    ss['I_Y'] = I_val / Y
                    G_val = ss.get('G', ss.get('g', 0))
                    if G_val > 0:
                        ss['G_Y'] = G_val / Y

                total_loss = 0.0
                matched = 0
                for t in targets:
                    model_val = ss.get(t.name, ss.get(t.name.upper(), None))
                    if model_val is None:
                        continue
                    try:
                        fval = float(model_val)
                        if np.isnan(fval):
                            continue
                        total_loss += t.weight * ((fval - t.value) / max(abs(t.value), 1e-6)) ** 2
                        matched += 1
                    except (TypeError, ValueError):
                        continue
                if matched == 0:
                    return 1e6
                return total_loss
            except Exception:
                return 1e6

        x0 = np.array([np.mean(bounds.get(n, (0.1, 0.9))) for n in param_names])
        bound_list = [bounds.get(n, (0.01, 10.0)) for n in param_names]

        result = minimize(loss, x0, method='Nelder-Mead',
                         options={'maxiter': 500, 'xatol': 1e-6})

        calibrated = {name: val for name, val in zip(param_names, result.x)}
        calibrated['loss'] = result.fun
        calibrated['converged'] = result.success
        return calibrated


class HistoricalForecastTest:
    """Pseudo out-of-sample forecast test across traditions."""

    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.calibrator = HistoricalCalibrator(data)

    def forecast_accuracy(self, model_class: Type, param_names: List[str],
                           bounds: Dict[str, tuple],
                           target_var: str = 'GDPC1',
                           calib_window: int = 40,
                           forecast_horizon: int = 20,
                           eval_start: str = '1970-01-01',
                           eval_end: str = '2015-01-01',
                           step_quarters: int = 20) -> pd.DataFrame:
        """Rolling forecast evaluation."""
        results = []
        start = pd.Timestamp(eval_start)
        end = pd.Timestamp(eval_end)
        step = pd.DateOffset(months=3 * step_quarters)

        t = start
        while t < end:
            calib_start = (t - pd.DateOffset(months=3 * calib_window)).strftime('%Y-%m-%d')
            calib_end = t.strftime('%Y-%m-%d')

            try:
                # Calibrate to history
                targets = self.calibrator.compute_targets(calib_start, calib_end)
                params = self.calibrator._optimize(model_class, targets, param_names, bounds)

                # Get actual future values
                forecast_end = (t + pd.DateOffset(months=3 * forecast_horizon)).strftime('%Y-%m-%d')
                actual = self.data[calib_end:forecast_end]
                if target_var not in actual.columns or len(actual) < 4:
                    t += step
                    continue

                actual_growth = actual[target_var].pct_change(4).dropna()
                if len(actual_growth) == 0:
                    t += step
                    continue

                # Model forecast (use steady-state growth as "forecast")
                clean_params = {k: v for k, v in params.items()
                               if k not in ('loss', 'converged', 'error')}
                model = model_class(**clean_params)
                r = model.solve(periods=forecast_horizon)

                if 'Y' in r.columns:
                    model_growth = r['Y'].pct_change().dropna().mean()
                elif hasattr(model, 'get_steady_state'):
                    ss = model.get_steady_state()
                    model_growth = ss.get('g', ss.get('growth', 0.03))
                else:
                    model_growth = 0.03

                actual_avg_growth = actual_growth.mean()
                forecast_error = model_growth - actual_avg_growth

                results.append({
                    'eval_date': t.strftime('%Y-Q%q') if hasattr(t, 'quarter') else t.strftime('%Y-%m'),
                    'actual_growth': actual_avg_growth,
                    'forecast_growth': model_growth,
                    'error': forecast_error,
                    'abs_error': abs(forecast_error),
                    'loss': params.get('loss', np.nan),
                })
            except Exception:
                pass

            t += step

        return pd.DataFrame(results)

    def era_comparison(self, models: Dict[str, tuple],
                        target_var: str = 'GDPC1') -> pd.DataFrame:
        """Compare model accuracy across historical eras."""
        rows = []
        for era_name, era in HISTORICAL_ERAS.items():
            for model_name, (model_class, param_names, bounds) in models.items():
                try:
                    result = self.calibrator.calibrate_to_era(
                        model_class, era_name, param_names, bounds)
                    rows.append({
                        'era': era['label'],
                        'model': model_name,
                        'loss': result.get('loss', np.nan),
                        'converged': result.get('converged', False),
                        **{k: v for k, v in result.items()
                           if k not in ('loss', 'converged', 'error')},
                    })
                except Exception:
                    rows.append({'era': era['label'], 'model': model_name, 'loss': np.nan})
        return pd.DataFrame(rows)
