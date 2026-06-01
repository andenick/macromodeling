"""
Model Calibration Infrastructure
==================================

Calibrate macroeconomic models to empirical targets using
optimization. Supports calibration from series_registry.json targets.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass


@dataclass
class CalibrationTarget:
    """A single empirical calibration target."""
    name: str
    value: float
    model_variable: str
    source: str = ""
    year: int = 0
    weight: float = 1.0
    tolerance: float = 0.05


class ModelCalibrator:
    """Calibrate a model to empirical targets by adjusting parameters."""

    def __init__(self, model: Any, targets: List[CalibrationTarget]):
        self.model = model
        self.targets = targets
        self.best_params: Dict[str, float] = {}
        self.best_loss: float = float('inf')

    def loss_function(self, param_values: np.ndarray,
                       param_names: List[str]) -> float:
        """Compute weighted sum of squared deviations from targets."""
        for name, val in zip(param_names, param_values):
            self.model.set_parameter(name, float(val))

        try:
            results = self.model.solve()
        except Exception:
            return 1e10

        loss = 0.0
        for target in self.targets:
            if target.model_variable in results.columns:
                model_val = results[target.model_variable].iloc[-1]
                deviation = (model_val - target.value) / max(abs(target.value), 1e-10)
                loss += target.weight * deviation ** 2
            else:
                loss += target.weight * 100

        return loss

    def calibrate(self, param_names: List[str],
                   bounds: Optional[List[tuple]] = None,
                   method: str = 'nelder-mead',
                   maxiter: int = 500) -> Dict[str, float]:
        """Run calibration optimization."""
        try:
            from scipy.optimize import minimize
        except ImportError:
            raise ImportError("scipy required for calibration")

        x0 = np.array([self.model.parameters[n] for n in param_names])

        if bounds is None:
            bounds = [(0.001, 10.0)] * len(param_names)

        result = minimize(
            self.loss_function, x0,
            args=(param_names,),
            method=method,
            options={'maxiter': maxiter, 'xatol': 1e-6}
        )

        self.best_loss = result.fun
        self.best_params = {n: float(v) for n, v in zip(param_names, result.x)}

        for n, v in self.best_params.items():
            self.model.set_parameter(n, v)

        return self.best_params

    def report(self) -> str:
        """Generate calibration report."""
        lines = ["Calibration Report", "=" * 40]
        lines.append(f"Loss: {self.best_loss:.6f}")
        lines.append(f"\nCalibrated Parameters:")
        for k, v in self.best_params.items():
            lines.append(f"  {k} = {v:.6f}")

        if self.model.results is not None:
            lines.append(f"\nTarget Fit:")
            for t in self.targets:
                if t.model_variable in self.model.results.columns:
                    mv = self.model.results[t.model_variable].iloc[-1]
                    pct_err = abs(mv - t.value) / max(abs(t.value), 1e-10) * 100
                    status = "OK" if pct_err < t.tolerance * 100 else "MISS"
                    lines.append(f"  [{status}] {t.name}: target={t.value:.4f} model={mv:.4f} err={pct_err:.1f}%")

        return "\n".join(lines)
