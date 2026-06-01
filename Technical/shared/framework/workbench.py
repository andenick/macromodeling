"""
Model Development Workbench
==============================

Build new models by typing equations, checking determinacy,
composing reusable blocks, and compiling to runnable models.
"""

import numpy as np
import pandas as pd
import re
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field


@dataclass
class EquationBlock:
    """A reusable mechanism extracted from an existing model."""
    name: str
    tradition: str
    equations: Dict[str, str]  # {endogenous_var: equation_string}
    inputs: Set[str] = field(default_factory=set)
    outputs: Set[str] = field(default_factory=set)
    parameters: Set[str] = field(default_factory=set)


EQUATION_BLOCKS = {
    'sim_consumption': EquationBlock(
        name='SIM Consumption', tradition='SFC',
        equations={'C': 'alpha1 * YD + alpha2 * V_lag'},
        inputs={'YD', 'V_lag'}, outputs={'C'}, parameters={'alpha1', 'alpha2'},
    ),
    'tobin_portfolio_2': EquationBlock(
        name='Tobin Portfolio (2-asset)', tradition='SFC',
        equations={'B_h': 'V * (lambda0 + lambda1 * r - lambda2 * (YD / V))',
                   'H_h': 'V - B_h'},
        inputs={'V', 'r', 'YD'}, outputs={'B_h', 'H_h'},
        parameters={'lambda0', 'lambda1', 'lambda2'},
    ),
    'markup_pricing': EquationBlock(
        name='Markup Pricing', tradition='SFC',
        equations={'P': '(1 + phi) * NHUC',
                   'UC': 'WB / Y',
                   'NHUC': '(1 - sigma_N) * UC + sigma_N * (1 + r_l) * UC_lag'},
        inputs={'WB', 'Y', 'UC_lag'}, outputs={'P', 'UC', 'NHUC'},
        parameters={'phi', 'sigma_N', 'r_l'},
    ),
    'taylor_rule': EquationBlock(
        name='Taylor Rule', tradition='NK',
        equations={'i': 'phi_pi * pi + phi_x * x + v'},
        inputs={'pi', 'x', 'v'}, outputs={'i'}, parameters={'phi_pi', 'phi_x'},
    ),
    'nk_phillips': EquationBlock(
        name='NK Phillips Curve', tradition='NK',
        equations={'pi': 'beta * pi_e + kappa * x'},
        inputs={'pi_e', 'x'}, outputs={'pi'}, parameters={'beta', 'kappa'},
    ),
    'competing_claims_wage': EquationBlock(
        name='Competing Claims Wage', tradition='Kaleckian',
        equations={'W': 'W_lag * (1 + omega_3 * (omega_0 - W_lag / P_lag))'},
        inputs={'W_lag', 'P_lag'}, outputs={'W'}, parameters={'omega_0', 'omega_3'},
    ),
    'fiscal_reaction': EquationBlock(
        name='Fiscal Reaction Function', tradition='SFC',
        equations={'gr_G': 'gr_base - beta1 * delta_pi - beta2 * (pi_lag - pi_T)'},
        inputs={'delta_pi', 'pi_lag'}, outputs={'gr_G'},
        parameters={'gr_base', 'beta1', 'beta2', 'pi_T'},
    ),
    'investment_accelerator': EquationBlock(
        name='Investment Accelerator', tradition='SFC',
        equations={'I': 'gamma * (K_target - K_lag) + DA',
                   'K_target': 'kappa * Y_lag'},
        inputs={'K_lag', 'Y_lag', 'DA'}, outputs={'I', 'K_target'},
        parameters={'gamma', 'kappa'},
    ),
    'harrodian_instability': EquationBlock(
        name='Harrodian Instability', tradition='Kaleckian',
        equations={'gamma_next': 'gamma + eta * (u - u_n)'},
        inputs={'gamma', 'u'}, outputs={'gamma_next'}, parameters={'eta', 'u_n'},
    ),
    'minsky_debt': EquationBlock(
        name='Minsky Debt Dynamics', tradition='Kaleckian',
        equations={'lambda_next': 'lambda_W + delta * s_R * (h*u/v + i*lambda_W) - g*lambda_W'},
        inputs={'lambda_W', 'u', 'g'}, outputs={'lambda_next'},
        parameters={'delta', 's_R', 'h', 'v', 'i'},
    ),
}


class ModelWorkbench:
    """Interactive model construction tool."""

    def __init__(self, name: str = "New Model"):
        self.name = name
        self.equations: Dict[str, str] = {}
        self.endogenous: Set[str] = set()
        self.parameters: Dict[str, float] = {}
        self.exogenous: Dict[str, float] = {}
        self._blocks: List[EquationBlock] = []

    def add_equation(self, eq_str: str, endogenous: str) -> None:
        """Add an equation. eq_str is the RHS (what endogenous equals)."""
        self.equations[endogenous] = eq_str
        self.endogenous.add(endogenous)

    def add_block(self, block_name: str) -> None:
        """Add a pre-built equation block."""
        block = EQUATION_BLOCKS.get(block_name)
        if block is None:
            raise ValueError(f"Unknown block: {block_name}. Available: {list(EQUATION_BLOCKS.keys())}")
        for var, eq in block.equations.items():
            self.add_equation(eq, var)
        self._blocks.append(block)

    def set_parameters(self, **kwargs) -> None:
        self.parameters.update(kwargs)

    def set_exogenous(self, **kwargs) -> None:
        self.exogenous.update(kwargs)

    def _extract_variables(self, eq_str: str) -> Set[str]:
        """Extract variable names from equation string."""
        tokens = re.findall(r'[A-Za-z_]\w*', eq_str)
        param_names = set(self.parameters.keys())
        reserved = {'max', 'min', 'abs', 'log', 'exp', 'sqrt', 'np'}
        return {t for t in tokens if t not in param_names and t not in reserved}

    def all_variables(self) -> Set[str]:
        """All variables referenced in equations."""
        all_vars = set()
        for eq in self.equations.values():
            all_vars.update(self._extract_variables(eq))
        all_vars.update(self.endogenous)
        return all_vars

    def undetermined(self) -> Set[str]:
        """Variables that appear in equations but have no equation determining them."""
        all_vars = self.all_variables()
        return all_vars - self.endogenous - set(self.exogenous.keys()) - {
            v + '_lag' for v in all_vars}  # _lag variants are previous-period values

    def check_determinacy(self) -> Dict:
        """Check if system is determined (N equations = N endogenous)."""
        n_eq = len(self.equations)
        n_endo = len(self.endogenous)
        undet = self.undetermined()
        return {
            'n_equations': n_eq,
            'n_endogenous': n_endo,
            'determined': n_eq == n_endo and len(undet) == 0,
            'undetermined_vars': undet,
            'overdetermined': n_eq > n_endo,
        }

    def dependency_graph(self) -> Dict[str, Set[str]]:
        """Which endogenous variables does each equation depend on?"""
        graph = {}
        for var, eq in self.equations.items():
            deps = self._extract_variables(eq)
            graph[var] = deps & self.endogenous
        return graph

    def solve_steady_state(self) -> Dict[str, float]:
        """Find steady state by iterating equations until convergence."""
        state = {v: 1.0 for v in self.endogenous}
        state.update(self.exogenous)
        state.update(self.parameters)

        for _ in range(1000):
            old_state = state.copy()
            for var, eq_str in self.equations.items():
                # Add _lag versions (= current value at SS)
                local = {**state}
                for v in self.endogenous:
                    local[v + '_lag'] = state.get(v, 1.0)
                try:
                    state[var] = eval(eq_str, {"__builtins__": {}, 'np': np, 'max': max, 'min': min, 'abs': abs}, local)
                except Exception:
                    pass

            if all(abs(state.get(v, 0) - old_state.get(v, 0)) < 1e-8
                   for v in self.endogenous):
                return {v: state[v] for v in self.endogenous}

        return {v: state[v] for v in self.endogenous}

    def to_model(self):
        """Compile workbench into a runnable MacroModel."""
        from framework.base_model import MacroModel

        wb = self

        class WorkbenchModel(MacroModel):
            tradition = "custom"

            def __init__(self):
                super().__init__(name=wb.name, description="Built with ModelWorkbench")
                for k, v in wb.parameters.items():
                    self.set_parameter(k, v)
                self.setup_model()

            def setup_model(self):
                for var in wb.endogenous:
                    self.add_variable(var, var, var_type='endogenous', initial_value=1.0)

            def solve(self, periods=100, **kwargs):
                state = {v: np.zeros(periods) for v in wb.endogenous}
                # Initialize with exogenous values or small positive numbers
                for v in wb.endogenous:
                    state[v][0] = wb.exogenous.get(v, kwargs.get(f'init_{v}', 1.0))

                for t in range(1, periods):
                    # Copy previous period as starting guess
                    for v in wb.endogenous:
                        state[v][t] = state[v][t-1]

                    for _ in range(300):
                        old = {v: state[v][t] for v in wb.endogenous}
                        for var, eq_str in wb.equations.items():
                            local = {**wb.parameters, **wb.exogenous}
                            for v in wb.endogenous:
                                local[v] = state[v][t]
                                local[v + '_lag'] = state[v][t-1]
                            try:
                                val = eval(eq_str, {"__builtins__": {}, 'np': np, 'max': max, 'min': min, 'abs': abs}, local)
                                if np.isfinite(val) and abs(val) < 1e15:
                                    state[var][t] = val
                            except Exception:
                                pass
                        if all(abs(state[v][t] - old[v]) < 1e-8 for v in wb.endogenous):
                            break

                self.results = pd.DataFrame(state)
                self.results.index.name = 'period'
                return self.results

        return WorkbenchModel()

    def summary(self) -> str:
        det = self.check_determinacy()
        lines = [f"Model: {self.name}",
                 f"Equations: {det['n_equations']}, Endogenous: {det['n_endogenous']}",
                 f"Determined: {det['determined']}"]
        if det['undetermined_vars']:
            lines.append(f"Undetermined: {det['undetermined_vars']}")
        if self._blocks:
            lines.append(f"Blocks: {[b.name for b in self._blocks]}")
        return "\n".join(lines)
