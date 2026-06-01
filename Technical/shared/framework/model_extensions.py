"""
Model Extensions for Cross-Tradition Comparability
======================================================

Extended versions of models that bridge tradition gaps.
Each extension adds a mechanism from another tradition while
preserving the core structure of the original.
"""

import numpy as np
import pandas as pd
from typing import Dict


def build_bm_fiscal():
    """BhaduriMarglin with fiscal shock capability (adds autonomous demand Z)."""
    from .workbench import ModelWorkbench
    wb = ModelWorkbench('BM-Fiscal')
    wb.add_equation('(g_0 + g_1 * u + g_2 * h + z) * v', 'Y_demand')
    wb.add_equation('(s_W + (s_Pi - s_W) * h) * u / v', 's_rate')
    wb.add_equation('Y_demand / v', 'u')
    wb.add_equation('g_0 + g_1 * u + g_2 * h', 'g')
    wb.add_equation('h * u / v', 'r')
    wb.set_parameters(g_0=0.02, g_1=0.10, g_2=0.10, s_W=0.30, s_Pi=0.90,
                      h=0.35, v=3.0, z=0.0)
    return wb


def build_sim_distribution():
    """ModelSIM with profit share (bridges SFC-Kaleckian)."""
    from .workbench import ModelWorkbench
    wb = ModelWorkbench('SIM-Distribution')
    wb.add_equation('C + G', 'Y')
    wb.add_equation('alpha1_w * (1-h) * YD + alpha1_r * h * YD + alpha2 * V_lag', 'C')
    wb.add_equation('(1 - theta) * Y', 'YD')
    wb.add_equation('theta * Y', 'T')
    wb.add_equation('V_lag + YD - C', 'V')
    wb.set_parameters(alpha1_w=0.9, alpha1_r=0.4, alpha2=0.2, h=0.35, theta=0.2)
    wb.set_exogenous(G=20)
    return wb


def build_conflict_with_output():
    """ConflictInflation with output determination (adds demand side)."""
    from .workbench import ModelWorkbench
    wb = ModelWorkbench('Conflict-Output')
    wb.add_equation('C + G', 'Y')
    wb.add_equation('alpha1 * (1 - theta) * Y + alpha2 * V_lag', 'C')
    wb.add_equation('theta * Y', 'T')
    wb.add_equation('V_lag + (1 - theta) * Y - C', 'V')
    wb.add_equation('Y / PR', 'N')
    wb.add_equation('N / N_full', 'e')
    wb.add_equation('omega_w0 + omega_w1 * e', 'omega_w')
    wb.add_equation('1 / (1 + markup)', 'omega_f')
    wb.add_equation('theta_w * (omega_w - omega) + theta_f * (omega_f - omega)', 'pi')
    wb.add_equation('omega + (omega_w + omega_f - 2 * omega) * 0.05', 'omega')
    wb.set_parameters(alpha1=0.8, alpha2=0.1, theta=0.2, PR=1.0, N_full=100,
                      omega_w0=0.2, omega_w1=0.5, markup=0.3,
                      theta_w=0.5, theta_f=0.5)
    wb.set_exogenous(G=20)
    return wb


def build_open_with_prices():
    """OPEN model with real exchange rate in trade equations."""
    from .workbench import ModelWorkbench
    wb = ModelWorkbench('OPEN-Prices')
    wb.add_equation('CN + GN + XN - IMN', 'YN')
    wb.add_equation('CS + GS + XS - IMS', 'YS')
    wb.add_equation('alpha1N * YDN + alpha2N * VN_lag', 'CN')
    wb.add_equation('alpha1S * YDS + alpha2S * VS_lag', 'CS')
    wb.add_equation('(1 - thetaN) * YN', 'YDN')
    wb.add_equation('(1 - thetaS) * YS', 'YDS')
    wb.add_equation('thetaN * YN', 'TN')
    wb.add_equation('thetaS * YS', 'TS')
    wb.add_equation('VN_lag + YDN - CN', 'VN')
    wb.add_equation('VS_lag + YDS - CS', 'VS')
    # Trade with price elasticity
    wb.add_equation('muN * YN * max(RER, 0.5)', 'IMN')
    wb.add_equation('muS * YS / max(RER, 0.5)', 'IMS')
    wb.add_equation('IMS / max(XR, 0.01)', 'XN')
    wb.add_equation('IMN * XR', 'XS')
    wb.add_equation('PN / (PS * XR)', 'RER')
    wb.add_equation('1.0', 'PN')
    wb.add_equation('1.0', 'PS')
    wb.set_parameters(alpha1N=0.6, alpha1S=0.7, alpha2N=0.4, alpha2S=0.3,
                      muN=0.15, muS=0.15, thetaN=0.2, thetaS=0.2)
    wb.set_exogenous(GN=20, GS=20, XR=1.0)
    return wb


# Registry of all extensions
EXTENSIONS = {
    'BM-Fiscal': build_bm_fiscal,
    'SIM-Distribution': build_sim_distribution,
    'Conflict-Output': build_conflict_with_output,
    'OPEN-Prices': build_open_with_prices,
}


def build_all_extensions() -> Dict:
    """Build all extended models and return as dict."""
    built = {}
    for name, builder in EXTENSIONS.items():
        try:
            wb = builder()
            model = wb.to_model()
            built[name] = (wb, model)
        except Exception as e:
            built[name] = None
    return built
