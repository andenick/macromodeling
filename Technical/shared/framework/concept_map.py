"""
Universal Parameter Glossary & Concept Map
=============================================

Maps economic concepts to tradition-specific parameter names.
Documents naming collisions. Provides translation utilities.
"""

from typing import Dict, Optional, List
from dataclasses import dataclass, field


CONCEPT_MAP = {
    'marginal_propensity_consume': {
        'description': 'Fraction of current income spent on consumption',
        'SFC': 'alpha1',
        'DSGE': None,
        'RBC': None,
        'Kaleckian': None,
        'OG': None,
        'typical_range': (0.3, 0.95),
    },
    'propensity_consume_wealth': {
        'description': 'Fraction of accumulated wealth spent per period',
        'SFC': 'alpha2',
        'DSGE': None,
        'Kaleckian': None,
        'typical_range': (0.05, 0.5),
    },
    'tax_rate': {
        'description': 'Effective proportional tax rate on income',
        'SFC': 'theta',
        'NK': None,
        'RBC': None,
        'typical_range': (0.10, 0.40),
    },
    'capital_share': {
        'description': 'Share of output going to capital / profits',
        'RBC': 'alpha',
        'DSGE': 'alpha',
        'OG': 'alpha',
        'Kaleckian': 'h',
        'SFC': None,
        'Sraffian': None,
        'typical_range': (0.20, 0.50),
    },
    'discount_factor': {
        'description': 'Household time preference (per period)',
        'DSGE': 'beta',
        'RBC': 'beta',
        'OG': 'beta',
        'HetAgent': 'beta',
        'SFC': None,
        'Kaleckian': None,
        'typical_range': (0.95, 0.999),
    },
    'depreciation_rate': {
        'description': 'Fraction of capital stock that depreciates per period',
        'RBC': 'delta',
        'DSGE': 'delta',
        'OG': 'delta',
        'SFC': 'delta',
        'typical_range': (0.01, 0.15),
    },
    'govt_spending': {
        'description': 'Level of government spending on goods and services',
        'SFC': 'G',
        'NK': 'G',
        'typical_range': (10, 100),
    },
    'profit_share': {
        'description': 'Share of output going to profits (1 - wage share)',
        'Kaleckian': 'h',
        'RBC': 'alpha',
        'SFC': None,
        'DSGE': None,
        'typical_range': (0.15, 0.50),
    },
    'inflation_sensitivity': {
        'description': 'How quickly inflation responds to output/utilization gap',
        'DSGE': 'kappa',
        'NK': 'kappa_p',
        'SFC': 'phi',
        'typical_range': (0.01, 0.5),
    },
    'taylor_rule_inflation': {
        'description': 'Central bank response coefficient to inflation',
        'DSGE': 'phi_pi',
        'typical_range': (1.1, 3.0),
    },
    'risk_aversion': {
        'description': 'Curvature of utility function (CRRA coefficient)',
        'DSGE': 'sigma',
        'RBC': 'sigma',
        'OG': 'sigma',
        'HetAgent': 'sigma_c',
        'typical_range': (1.0, 5.0),
    },
    'savings_rate': {
        'description': 'Fraction of income saved',
        'RBC': 's',
        'Kaleckian': 's_Pi',
        'SFC': None,
        'typical_range': (0.05, 0.40),
    },
    'import_propensity': {
        'description': 'Fraction of income spent on imports',
        'SFC': 'mu',
        'Kaleckian': 'm',
        'typical_range': (0.05, 0.40),
    },
    'interest_rate': {
        'description': 'Policy-relevant interest rate',
        'SFC': 'r',
        'Kaleckian': 'i_rate',
        'DSGE': None,
        'typical_range': (0.0, 0.15),
    },
    'investment_accelerator': {
        'description': 'Speed of capital adjustment to target',
        'SFC': 'gamma',
        'Kaleckian': 'gamma_u',
        'typical_range': (0.05, 0.30),
    },
    'markup': {
        'description': 'Price over unit cost',
        'SFC': 'phi',
        'Kaleckian': 'markup',
        'typical_range': (0.10, 0.50),
    },
}

COLLISIONS = {
    'h': {
        'Kaleckian': ('profit_share', '0.15-0.50', 'Share of output to profits'),
        'DSGE': ('habit_formation', '0.3-0.8', 'Persistence in consumption habits'),
        'warning': 'DIFFERENT CONCEPTS. Do NOT map between traditions.',
    },
    'sigma': {
        'DSGE': ('risk_aversion', '1-5', 'CRRA utility curvature'),
        'RBC': ('risk_aversion', '1-5', 'Same as DSGE'),
        'Kaleckian': ('inventory_ratio', '0.1-0.3', 'Target inventory-to-sales'),
        'SFC': ('inventory_target', '0.1-0.3', 'Normal inventory-to-sales'),
        'warning': 'DSGE/RBC sigma ≠ Kaleckian/SFC sigma. Completely different concepts.',
    },
    'alpha': {
        'RBC': ('capital_share', '0.25-0.45', 'Output elasticity of capital'),
        'DSGE': ('capital_share', '0.25-0.45', 'Same as RBC'),
        'SFC': ('MPC', '0.3-0.9', 'Marginal propensity to consume'),
        'warning': 'RBC alpha ≠ SFC alpha. Capital share vs consumption propensity.',
    },
    'r': {
        'SFC': ('bill_rate', '0.01-0.10', 'Exogenous, set by central bank'),
        'RBC': ('real_return', '0.01-0.10', 'Endogenous, marginal product of capital'),
        'DSGE': ('nominal_rate', '0.01-0.10', 'Endogenous from Taylor rule'),
        'Kaleckian': ('profit_rate', '0.05-0.30', 'Endogenous: h*u/v'),
        'warning': 'Same letter, four different determination mechanisms.',
    },
    'v': {
        'Kaleckian': ('capital_output_ratio', '1-5', 'K/Y ratio'),
        'DSGE': ('monetary_shock', 'AR(1)', 'Monetary policy shock process'),
        'warning': 'Completely different.',
    },
}

VARIABLE_TRANSLATIONS = {
    'output': {
        'SFC': {'var': 'Y', 'type': 'nominal_level', 'units': 'dollars', 'typical': 100},
        'DSGE': {'var': 'y', 'type': 'log_deviation', 'units': 'percent', 'typical': 0},
        'RBC': {'var': 'Y', 'type': 'real_level', 'units': 'goods', 'typical': 1},
        'Kaleckian': {'var': 'u', 'type': 'utilization_rate', 'units': 'fraction', 'typical': 0.75},
        'NK': {'var': 'Y', 'type': 'real_level', 'units': 'dollars', 'typical': 100},
        'OG': {'var': 'Y', 'type': 'real_level', 'units': 'goods', 'typical': 0.5},
        'ABM': {'var': 'GDP', 'type': 'real_level', 'units': 'goods', 'typical': 200},
    },
    'interest_rate': {
        'SFC': {'var': 'r', 'meaning': 'Bill rate, exogenous policy instrument'},
        'DSGE': {'var': 'r', 'meaning': 'Nominal rate, endogenous from Taylor rule'},
        'RBC': {'var': 'r', 'meaning': 'Real return on capital, endogenous from FOC'},
        'Kaleckian': {'var': 'r', 'meaning': 'Profit rate h*u/v, endogenous from distribution'},
    },
    'inflation': {
        'SFC': {'var': 'PI', 'meaning': 'Price change from markup dynamics'},
        'DSGE': {'var': 'pi', 'meaning': 'Forward-looking Phillips curve'},
        'Kaleckian': {'var': 'pi', 'meaning': 'Conflicting claims / aspiration gap'},
    },
}


def normalize_response(baseline_val, shocked_val, output_type: str) -> float:
    """Normalize any model's response to % deviation from baseline."""
    if output_type in ('nominal_level', 'real_level'):
        if abs(baseline_val) > 1e-10:
            return (shocked_val - baseline_val) / abs(baseline_val) * 100
        return shocked_val - baseline_val
    elif output_type == 'log_deviation':
        return (shocked_val - baseline_val) * 100
    elif output_type in ('utilization_rate', 'fraction'):
        return (shocked_val - baseline_val) * 100
    elif output_type == 'percent':
        return shocked_val - baseline_val
    return shocked_val - baseline_val


def translate_concept(concept: str, from_tradition: str, to_tradition: str) -> str:
    """Translate a parameter concept between traditions."""
    if concept not in CONCEPT_MAP:
        return f"Unknown concept: {concept}"
    cmap = CONCEPT_MAP[concept]
    from_param = cmap.get(from_tradition)
    to_param = cmap.get(to_tradition)
    if from_param is None:
        return f"{from_tradition} has no equivalent for '{concept}'"
    if to_param is None:
        return f"{to_tradition} has no equivalent for '{concept}' (uses different mechanism)"
    return f"{from_tradition}.{from_param} → {to_tradition}.{to_param}"


def get_collision_warning(param_name: str) -> Optional[str]:
    """Check if a parameter name has different meanings across traditions."""
    if param_name in COLLISIONS:
        return COLLISIONS[param_name]['warning']
    return None
