"""
Comparable Calibration Profiles
==================================

Universal economic conditions mapped to tradition-specific parameters.
Each profile represents a set of observable macro facts that all traditions
should try to match using their own structural parameters.
"""

import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field


@dataclass
class CalibrationProfile:
    """A set of observable economic conditions."""
    name: str
    conditions: Dict[str, float] = field(default_factory=dict)

    def __repr__(self):
        return f"CalibrationProfile('{self.name}', {len(self.conditions)} conditions)"


# Pre-built profiles from FRED data
US_PROFILES = {
    'golden_age': CalibrationProfile('US Golden Age (1947-73)', {
        'C_Y': 0.606, 'I_Y': 0.112, 'G_Y': 0.324,
        'unemployment': 0.048, 'inflation': 0.009, 'interest_rate': 0.041,
        'growth_rate': 0.013, 'labor_share': 0.501, 'saving_rate': 0.116,
    }),
    'stagflation': CalibrationProfile('US Stagflation (1973-82)', {
        'C_Y': 0.625, 'I_Y': 0.126, 'G_Y': 0.263,
        'unemployment': 0.070, 'inflation': 0.029, 'interest_rate': 0.097,
        'growth_rate': 0.007, 'labor_share': 0.486, 'saving_rate': 0.118,
    }),
    'great_moderation': CalibrationProfile('US Great Moderation (1983-2007)', {
        'C_Y': 0.646, 'I_Y': 0.147, 'G_Y': 0.230,
        'unemployment': 0.059, 'inflation': 0.010, 'interest_rate': 0.055,
        'growth_rate': 0.011, 'labor_share': 0.457, 'saving_rate': 0.068,
    }),
    'gfc': CalibrationProfile('US GFC (2007-09)', {
        'C_Y': 0.674, 'I_Y': 0.149, 'G_Y': 0.206,
        'unemployment': 0.063, 'inflation': 0.005, 'interest_rate': 0.022,
        'growth_rate': -0.007, 'labor_share': 0.443, 'saving_rate': 0.042,
    }),
    'post_gfc': CalibrationProfile('US Post-GFC (2009-20)', {
        'C_Y': 0.674, 'I_Y': 0.165, 'G_Y': 0.185,
        'unemployment': 0.064, 'inflation': 0.006, 'interest_rate': 0.006,
        'growth_rate': 0.008, 'labor_share': 0.429, 'saving_rate': 0.061,
    }),
    'covid': CalibrationProfile('US COVID Era (2020-24)', {
        'C_Y': 0.686, 'I_Y': 0.185, 'G_Y': 0.172,
        'unemployment': 0.050, 'inflation': 0.016, 'interest_rate': 0.025,
        'growth_rate': 0.015, 'labor_share': 0.429, 'saving_rate': 0.082,
    }),
}


def calibrate_sfc_sim(profile: CalibrationProfile) -> Dict:
    """Map universal conditions to ModelSIM parameters."""
    c = profile.conditions
    theta = c.get('G_Y', 0.20)
    # At SS: Y* = G/theta, C* = (1-theta)*Y*, alpha3 = (1-alpha1)/alpha2
    # C/Y = alpha1*(1-theta) + alpha2 * alpha3 * (1-theta)
    # Simplify: C/Y ≈ (1-theta) at SS → alpha1 from C/Y and theta
    C_Y = c.get('C_Y', 0.68)
    alpha1 = min(0.95, max(0.3, C_Y / (1 - theta) * 0.85))
    alpha2 = (1 - alpha1) / 4  # alpha3 = 4 (typical wealth/income ratio)
    return {'alpha1': alpha1, 'alpha2': alpha2, 'theta': theta, 'G': 20.0}


def calibrate_rbc(profile: CalibrationProfile) -> Dict:
    """Map universal conditions to BasicRBC / Solow parameters."""
    c = profile.conditions
    alpha = 1 - c.get('labor_share', 0.60)  # capital share = 1 - labor share
    beta = 1 / (1 + c.get('interest_rate', 0.04))
    delta = c.get('I_Y', 0.18) / 3.0  # I/Y = delta * K/Y, assume K/Y ≈ 3
    s = c.get('saving_rate', 0.06) + c.get('I_Y', 0.18)  # gross saving ≈ personal + investment
    s = min(0.40, max(0.10, s))
    return {'alpha': alpha, 'beta': min(0.999, beta), 'delta': delta, 's': s}


def calibrate_kaleckian(profile: CalibrationProfile) -> Dict:
    """Map universal conditions to BhaduriMarglin parameters."""
    c = profile.conditions
    h = 1 - c.get('labor_share', 0.60)  # profit share
    g = c.get('growth_rate', 0.02)
    # From g = g_0 + g_1*u + g_2*h, assume u ≈ 0.8
    # and s = (s_W + (s_Pi-s_W)*h)*u/v
    g_0 = max(0.005, g * 0.3)
    g_1 = 0.10
    g_2 = 0.10
    return {'g_0': g_0, 'g_1': g_1, 'g_2': g_2, 'h': h, 's_Pi': 0.8}


def calibrate_dsge(profile: CalibrationProfile) -> Dict:
    """Map universal conditions to BasicNK parameters."""
    c = profile.conditions
    beta = 1 / (1 + c.get('interest_rate', 0.04))
    kappa = c.get('inflation', 0.02) * 10  # rough Phillips curve calibration
    kappa = max(0.01, min(0.5, kappa))
    phi_pi = 1.5  # standard Taylor
    return {'beta': min(0.999, beta), 'kappa': kappa, 'phi_pi': phi_pi}


def calibrate_olg(profile: CalibrationProfile) -> Dict:
    """Map universal conditions to DiamondOLG parameters."""
    c = profile.conditions
    alpha = 1 - c.get('labor_share', 0.60)
    n = c.get('growth_rate', 0.02) / 2  # population growth ≈ half of total growth
    return {'alpha': alpha, 'sigma': 2.0, 'n': max(0.0, n)}


CALIBRATORS = {
    'SFC': calibrate_sfc_sim,
    'RBC': calibrate_rbc,
    'Kaleckian': calibrate_kaleckian,
    'DSGE': calibrate_dsge,
    'OG': calibrate_olg,
}


def calibrate_all(profile: CalibrationProfile) -> Dict[str, Dict]:
    """Calibrate all traditions to the same profile."""
    results = {}
    for tradition, calibrator in CALIBRATORS.items():
        try:
            results[tradition] = calibrator(profile)
        except Exception as e:
            results[tradition] = {'error': str(e)}
    return results
