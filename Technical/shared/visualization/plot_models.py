"""
Model Visualization Module
===========================

Plotting and visualization tools for SFC model results.

Provides functions to:
- Plot time series of model variables
- Create multi-panel comparison charts
- Visualize portfolio allocation
- Generate calibration quality charts
- Create publication-quality figures

Author: Claude (MacroModeling Project)
Date: 2025-10-10
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Optional, Dict, Tuple
from pathlib import Path


# Set publication-quality defaults
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 14


def plot_time_series(
    data: pd.DataFrame,
    variables: List[str],
    title: str = "Model Simulation Results",
    ylabel: str = "Value",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time series for specified variables.

    Parameters:
    -----------
    data : pd.DataFrame
        Model results DataFrame
    variables : List[str]
        List of variable names to plot
    title : str
        Chart title
    ylabel : str
        Y-axis label
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    plt.Figure
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    for var in variables:
        if var in data.columns:
            ax.plot(data.index, data[var], label=var, linewidth=2)
        else:
            print(f"Warning: Variable '{var}' not found in data")

    ax.set_xlabel("Period", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_model_comparison(
    data: pd.DataFrame,
    variables: List[str],
    title: str = "Model Variables",
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create multi-panel comparison of model variables.

    Parameters:
    -----------
    data : pd.DataFrame
        Model results
    variables : List[str]
        Variables to plot (max 9 for 3x3 grid)
    title : str
        Overall title
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Path to save

    Returns:
    --------
    plt.Figure
        Figure object
    """
    n_vars = len(variables)
    n_rows = int(np.ceil(n_vars / 3))
    n_cols = min(3, n_vars)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_vars == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, var in enumerate(variables):
        if var in data.columns:
            axes[i].plot(data.index, data[var], linewidth=2, color=f'C{i}')
            axes[i].set_title(var, fontweight='bold')
            axes[i].set_xlabel("Period")
            axes[i].grid(True, alpha=0.3)
        else:
            axes[i].text(0.5, 0.5, f"'{var}' not found",
                        ha='center', va='center',
                        transform=axes[i].transAxes)

    # Hide extra subplots
    for i in range(n_vars, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(title, fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_portfolio_allocation(
    data: pd.DataFrame,
    wealth_var: str = 'V',
    asset_vars: Dict[str, str] = None,
    title: str = "Portfolio Allocation Over Time",
    figsize: Tuple[int, int] = (12, 7),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot portfolio allocation as stacked area chart.

    Parameters:
    -----------
    data : pd.DataFrame
        Model results
    wealth_var : str
        Total wealth variable name
    asset_vars : Dict[str, str]
        Dict mapping asset names to column names
        e.g., {'Money': 'H_h', 'Bonds': 'B_h'}
    title : str
        Chart title
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Save path

    Returns:
    --------
    plt.Figure
        Figure object
    """
    if asset_vars is None:
        asset_vars = {'Money': 'H_h', 'Bonds': 'B_h'}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[2, 1])

    # Calculate shares
    shares = pd.DataFrame(index=data.index)
    for name, var in asset_vars.items():
        if var in data.columns:
            shares[name] = data[var] / data[wealth_var] * 100
        else:
            shares[name] = 0.0

    # Stacked area chart
    ax1.stackplot(data.index, *[shares[name] for name in asset_vars.keys()],
                  labels=list(asset_vars.keys()), alpha=0.7)
    ax1.set_ylabel("Portfolio Share (%)", fontsize=11)
    ax1.set_title(title, fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)

    # Asset levels
    for name, var in asset_vars.items():
        if var in data.columns:
            ax2.plot(data.index, data[var], label=name, linewidth=2)

    ax2.set_xlabel("Period", fontsize=11)
    ax2.set_ylabel("Asset Holdings (billions)", fontsize=11)
    ax2.legend(loc='best', framealpha=0.9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_calibration_fit(
    actual: pd.Series,
    fitted: pd.Series,
    variable_name: str = "Variable",
    figsize: Tuple[int, int] = (14, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot actual vs fitted values for calibration.

    Parameters:
    -----------
    actual : pd.Series
        Actual data
    fitted : pd.Series
        Fitted/predicted values
    variable_name : str
        Variable name for labels
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Save path

    Returns:
    --------
    plt.Figure
        Figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Time series comparison
    ax1.plot(actual.index, actual, label='Actual', linewidth=2, alpha=0.7)
    ax1.plot(fitted.index, fitted, label='Fitted', linewidth=2, alpha=0.7, linestyle='--')
    ax1.set_xlabel("Period", fontsize=11)
    ax1.set_ylabel(variable_name, fontsize=11)
    ax1.set_title(f"{variable_name}: Actual vs Fitted", fontweight='bold')
    ax1.legend(loc='best', framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Scatter plot
    ax2.scatter(actual, fitted, alpha=0.5, s=20)

    # 45-degree line
    min_val = min(actual.min(), fitted.min())
    max_val = max(actual.max(), fitted.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='45° line')

    ax2.set_xlabel(f"Actual {variable_name}", fontsize=11)
    ax2.set_ylabel(f"Fitted {variable_name}", fontsize=11)
    ax2.set_title("Actual vs Fitted Scatter", fontweight='bold')
    ax2.legend(loc='best', framealpha=0.9)
    ax2.grid(True, alpha=0.3)

    # Calculate R²
    residuals = actual - fitted
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((actual - actual.mean())**2)
    r_squared = 1 - (ss_res / ss_tot)

    ax2.text(0.05, 0.95, f"R² = {r_squared:.4f}",
            transform=ax2.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def plot_consistency_checks(
    residuals: pd.DataFrame,
    title: str = "Stock-Flow Consistency Checks",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot accounting consistency residuals.

    Parameters:
    -----------
    residuals : pd.DataFrame
        Residuals from consistency checks
    title : str
        Chart title
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Save path

    Returns:
    --------
    plt.Figure
        Figure object
    """
    n_checks = len(residuals.columns)
    n_rows = int(np.ceil(n_checks / 2))

    fig, axes = plt.subplots(n_rows, 2, figsize=figsize)
    axes = axes.flatten()

    for i, col in enumerate(residuals.columns):
        axes[i].plot(residuals.index, residuals[col], linewidth=1.5)
        axes[i].axhline(y=0, color='r', linestyle='--', linewidth=1, alpha=0.7)
        axes[i].set_title(col, fontweight='bold')
        axes[i].set_xlabel("Period")
        axes[i].set_ylabel("Residual")
        axes[i].grid(True, alpha=0.3)

        # Add max residual annotation
        max_res = residuals[col].abs().max()
        axes[i].text(0.02, 0.98, f"Max: {max_res:.2e}",
                    transform=axes[i].transAxes,
                    verticalalignment='top',
                    fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

    # Hide extra subplots
    for i in range(n_checks, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


def create_model_summary_figure(
    results: pd.DataFrame,
    model_name: str = "SFC Model",
    key_vars: List[str] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create comprehensive summary figure for a model simulation.

    Parameters:
    -----------
    results : pd.DataFrame
        Model results
    model_name : str
        Model name for title
    key_vars : List[str], optional
        Key variables to highlight
    save_path : str, optional
        Save path

    Returns:
    --------
    plt.Figure
        Figure object
    """
    if key_vars is None:
        key_vars = ['Y', 'C', 'V']

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)

    # Main variables
    ax1 = fig.add_subplot(gs[0, :])
    for var in key_vars:
        if var in results.columns:
            ax1.plot(results.index, results[var], label=var, linewidth=2)
    ax1.set_title(f"{model_name}: Key Variables", fontweight='bold', fontsize=12)
    ax1.set_xlabel("Period")
    ax1.set_ylabel("Value (billions)")
    ax1.legend(loc='best', framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # Growth rates
    ax2 = fig.add_subplot(gs[1, 0])
    if 'Y' in results.columns:
        growth = results['Y'].pct_change() * 100
        ax2.plot(results.index, growth, linewidth=1.5, color='darkblue')
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=1, alpha=0.7)
        ax2.set_title("GDP Growth Rate", fontweight='bold')
        ax2.set_xlabel("Period")
        ax2.set_ylabel("Growth Rate (%)")
        ax2.grid(True, alpha=0.3)

    # Wealth/Income ratio
    ax3 = fig.add_subplot(gs[1, 1])
    if 'V' in results.columns and 'Y' in results.columns:
        ratio = results['V'] / results['Y']
        ax3.plot(results.index, ratio, linewidth=2, color='darkgreen')
        ax3.set_title("Wealth/Income Ratio", fontweight='bold')
        ax3.set_xlabel("Period")
        ax3.set_ylabel("Ratio")
        ax3.grid(True, alpha=0.3)

    # Distribution table
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')

    # Calculate summary statistics
    final_period = results.iloc[-1]
    summary_data = []
    for var in key_vars:
        if var in results.columns:
            summary_data.append([
                var,
                f"${final_period[var]:,.2f}",
                f"${results[var].mean():,.2f}",
                f"${results[var].std():,.2f}"
            ])

    if summary_data:
        table = ax4.table(cellText=summary_data,
                         colLabels=['Variable', 'Final Value', 'Mean', 'Std Dev'],
                         cellLoc='center',
                         loc='center',
                         colWidths=[0.2, 0.25, 0.25, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # Style header
        for i in range(4):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')

    fig.suptitle(f"{model_name} - Simulation Summary",
                fontsize=16, fontweight='bold', y=0.995)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    return fig


# Example usage
if __name__ == "__main__":
    print("=" * 80)
    print("Model Visualization Module - Demo")
    print("=" * 80)
    print()

    # Create synthetic data for demonstration
    periods = 100
    data = pd.DataFrame({
        'Y': 50 + np.cumsum(np.random.randn(periods) * 0.5),
        'C': 40 + np.cumsum(np.random.randn(periods) * 0.4),
        'V': 100 + np.cumsum(np.random.randn(periods) * 0.3),
        'H_h': 30 + np.cumsum(np.random.randn(periods) * 0.2),
        'B_h': 70 + np.cumsum(np.random.randn(periods) * 0.3),
    })

    # Test time series plot
    print("Creating time series plot...")
    fig1 = plot_time_series(data, ['Y', 'C'], title="GDP and Consumption")
    plt.show()

    # Test portfolio allocation
    print("\nCreating portfolio allocation chart...")
    fig2 = plot_portfolio_allocation(data, asset_vars={'Money': 'H_h', 'Bonds': 'B_h'})
    plt.show()

    # Test model summary
    print("\nCreating model summary figure...")
    fig3 = create_model_summary_figure(data, model_name="Demo Model", key_vars=['Y', 'C', 'V'])
    plt.show()

    print("\n" + "=" * 80)
    print("Visualization module demo complete!")
    print("=" * 80)
