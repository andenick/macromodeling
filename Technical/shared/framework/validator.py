"""
Model Validation Framework
============================

Generic validation harness for macroeconomic models.
Runs accounting checks, steady-state convergence, and
shock response sanity tests.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    """Result of a single validation check."""
    name: str
    passed: bool
    value: float
    threshold: float
    message: str = ""


class ModelValidator:
    """Generic validation harness for macro models."""

    def __init__(self, model: Any):
        self.model = model
        self.results: List[ValidationResult] = []

    def check_convergence(self, variable: str, periods: int = 100,
                           window: int = 10, tol: float = 1e-4) -> ValidationResult:
        """Check if a variable converges to steady state."""
        if self.model.results is None:
            self.model.solve(periods=periods)

        r = self.model.results
        if variable not in r.columns:
            return ValidationResult(f"convergence_{variable}", False, np.nan, tol,
                                     f"Variable {variable} not in results")

        tail = r[variable].iloc[-window:]
        variation = tail.std() / max(abs(tail.mean()), 1e-10)

        result = ValidationResult(
            name=f"convergence_{variable}",
            passed=variation < tol,
            value=variation,
            threshold=tol,
            message=f"CV={variation:.2e} (threshold {tol:.0e})"
        )
        self.results.append(result)
        return result

    def check_non_negative(self, variables: List[str]) -> List[ValidationResult]:
        """Check that specified variables never go negative."""
        results = []
        r = self.model.results
        for var in variables:
            if var not in r.columns:
                continue
            min_val = r[var].min()
            result = ValidationResult(
                name=f"non_negative_{var}",
                passed=min_val >= -1e-10,
                value=min_val,
                threshold=0.0,
                message=f"min={min_val:.4f}"
            )
            results.append(result)
            self.results.append(result)
        return results

    def check_finite(self, variables: Optional[List[str]] = None) -> List[ValidationResult]:
        """Check that all (or specified) variables are finite."""
        r = self.model.results
        if variables is None:
            variables = list(r.columns)

        results = []
        for var in variables:
            if var not in r.columns:
                continue
            is_finite = np.all(np.isfinite(r[var].values))
            result = ValidationResult(
                name=f"finite_{var}",
                passed=bool(is_finite),
                value=0 if is_finite else np.count_nonzero(~np.isfinite(r[var].values)),
                threshold=0,
                message="all finite" if is_finite else f"{int(~is_finite)} non-finite values"
            )
            results.append(result)
            self.results.append(result)
        return results

    def check_shock_direction(self, param_name: str, param_delta: float,
                                target_var: str, expected_sign: int,
                                periods: int = 80) -> ValidationResult:
        """Check that a parameter shock moves a variable in the expected direction.

        Args:
            param_name: Parameter to shock
            param_delta: Size of shock (additive)
            target_var: Variable to check
            expected_sign: +1 for increase, -1 for decrease
            periods: Simulation length
        """
        base_results = self.model.solve(periods=periods)
        base_val = base_results[target_var].iloc[-1]

        original = self.model.parameters[param_name]
        self.model.set_parameter(param_name, original + param_delta)
        shock_results = self.model.solve(periods=periods)
        shock_val = shock_results[target_var].iloc[-1]
        self.model.set_parameter(param_name, original)
        self.model.solve(periods=periods)

        actual_sign = 1 if shock_val > base_val else (-1 if shock_val < base_val else 0)

        result = ValidationResult(
            name=f"shock_{param_name}_on_{target_var}",
            passed=actual_sign == expected_sign,
            value=shock_val - base_val,
            threshold=0,
            message=f"delta={shock_val - base_val:+.4f} (expected {'positive' if expected_sign > 0 else 'negative'})"
        )
        self.results.append(result)
        return result

    def check_accounting(self) -> Optional[ValidationResult]:
        """Run the model's own accounting checks if available."""
        if not hasattr(self.model, 'check_accounting'):
            return None

        checks = self.model.check_accounting()
        max_residual = max(abs(v) for v in checks.values())
        all_pass = max_residual < 1e-4

        result = ValidationResult(
            name="accounting_identities",
            passed=all_pass,
            value=max_residual,
            threshold=1e-4,
            message="; ".join(f"{k}={v:.6f}" for k, v in checks.items())
        )
        self.results.append(result)
        return result

    def run_all(self, periods: int = 100,
                convergence_vars: Optional[List[str]] = None,
                non_negative_vars: Optional[List[str]] = None) -> Dict[str, bool]:
        """Run a standard battery of checks."""
        self.results = []

        if self.model.results is None:
            self.model.solve(periods=periods)

        self.check_finite()
        self.check_accounting()

        if convergence_vars:
            for var in convergence_vars:
                self.check_convergence(var, periods=periods)

        if non_negative_vars:
            self.check_non_negative(non_negative_vars)

        return self.summary()

    def summary(self) -> Dict[str, bool]:
        """Return summary of all checks."""
        return {r.name: r.passed for r in self.results}

    def report(self) -> str:
        """Human-readable report of all validation results."""
        lines = [f"Validation Report: {self.model.name}",
                 f"{'=' * 50}"]
        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        lines.append(f"Results: {passed}/{total} passed\n")

        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"  [{status}] {r.name}: {r.message}")

        return "\n".join(lines)
