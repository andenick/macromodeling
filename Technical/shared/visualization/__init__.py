"""
MacroModeling - Visualization Module
========================================

Plotting and visualization tools for SFC model results.

Functions:
----------
- plot_time_series: Plot time series of variables
- plot_model_comparison: Multi-panel variable comparison
- plot_portfolio_allocation: Portfolio allocation charts
- plot_calibration_fit: Actual vs fitted plots
- plot_consistency_checks: Accounting residuals
- create_model_summary_figure: Comprehensive summary chart

Author: Claude (MacroModeling Project)
Date: 2025-10-10
"""

from .plot_models import (
    plot_time_series,
    plot_model_comparison,
    plot_portfolio_allocation,
    plot_calibration_fit,
    plot_consistency_checks,
    create_model_summary_figure
)

__all__ = [
    'plot_time_series',
    'plot_model_comparison',
    'plot_portfolio_allocation',
    'plot_calibration_fit',
    'plot_consistency_checks',
    'create_model_summary_figure'
]
