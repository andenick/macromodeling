"""
Basic New Keynesian 3-Equation Model
======================================

The canonical NK model: IS curve + Phillips curve + Taylor rule.
Based on Gali (2015) Ch. 3.

Equations (log-linearised around steady state):
    x_t = E[x_{t+1}] - sigma^{-1} * (i_t - E[pi_{t+1}] - r_n)     (IS curve)
    pi_t = beta * E[pi_{t+1}] + kappa * x_t                          (NK Phillips curve)
    i_t = phi_pi * pi_t + phi_x * x_t + v_t                          (Taylor rule)

where x = output gap, pi = inflation, i = nominal interest rate,
r_n = natural rate, v_t = monetary policy shock.
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class BasicNK(MacroModel):

    tradition = "DSGE"
    OUTPUT_MAP = {
        'output': 'x', 'employment': None, 'inflation': 'pi',
        'interest_rate': 'i', 'distribution': None,
    }
    SHOCK_MAP = {
        'monetary': {'param': 'shock_size', 'method': 'solve_kwarg'},
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Basic NK 3-Equation", tradition="DSGE",
            source_reference="Gali (2015) Ch. 3",
            has_prices=True, has_expectations=True,
            solution_method="MSV (minimum state variable)",
            equations=[
                ModelEquation("NK.1", r"x_t = E_t x_{t+1} - \sigma^{-1}(i_t - E_t\pi_{t+1} - r_n)", "IS curve", ["x","i","pi"]),
                ModelEquation("NK.2", r"\pi_t = \beta E_t\pi_{t+1} + \kappa x_t", "NK Phillips curve", ["pi","x"]),
                ModelEquation("NK.3", r"i_t = \phi_\pi\pi_t + \phi_x x_t + v_t", "Taylor rule", ["i","pi","x","v"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['forward_expectations', 'central_bank', 'markup_pricing'],
        )

    def __init__(
        self,
        beta: float = 0.99,
        sigma: float = 1.0,
        kappa: float = 0.3,
        phi_pi: float = 1.5,
        phi_x: float = 0.5,
        rho_v: float = 0.5,
    ):
        super().__init__(
            name="Basic NK 3-Equation",
            description="IS + Phillips Curve + Taylor Rule (Gali 2015)"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('kappa', kappa)
        self.set_parameter('phi_pi', phi_pi)
        self.set_parameter('phi_x', phi_x)
        self.set_parameter('rho_v', rho_v)
        self._compute_solution()
        self.setup_model()

    def setup_model(self) -> None:
        self.add_variable('x', 'Output gap', var_type='endogenous')
        self.add_variable('pi', 'Inflation', var_type='endogenous')
        self.add_variable('i', 'Nominal interest rate', var_type='endogenous')
        self.add_variable('v', 'Monetary policy shock', var_type='exogenous')

    def _compute_solution(self):
        """Solve for the MSV (minimum state variable) solution.

        With v_t as the only state variable and v_t = rho_v * v_{t-1} + eps_t,
        the solution takes the form:
            x_t = psi_xv * v_t
            pi_t = psi_piv * v_t
        """
        p = self.parameters
        beta, sigma, kappa = p['beta'], p['sigma'], p['kappa']
        phi_pi, phi_x, rho_v = p['phi_pi'], p['phi_x'], p['rho_v']

        # From the IS and Phillips curve with rational expectations:
        # x_t = rho_v * psi_xv * v_t - (1/sigma) * (phi_pi * psi_piv * v_t + phi_x * psi_xv * v_t - rho_v * psi_piv * v_t)
        # => psi_xv = rho_v * psi_xv - (1/sigma) * ((phi_pi - rho_v) * psi_piv + phi_x * psi_xv + 1)
        # pi_t = beta * rho_v * psi_piv * v_t + kappa * psi_xv * v_t
        # => psi_piv = beta * rho_v * psi_piv + kappa * psi_xv

        # System:
        # (1 - rho_v + phi_x/sigma) * psi_xv + (phi_pi - rho_v)/sigma * psi_piv = -1/sigma
        # -kappa * psi_xv + (1 - beta*rho_v) * psi_piv = 0

        A_mat = np.array([
            [1 - rho_v + phi_x / sigma, (phi_pi - rho_v) / sigma],
            [-kappa, 1 - beta * rho_v]
        ])
        b_vec = np.array([-1.0 / sigma, 0.0])

        psi = np.linalg.solve(A_mat, b_vec)
        self._psi_xv = psi[0]
        self._psi_piv = psi[1]

    def impulse_response(self, shock_size: float = 1.0, periods: int = 40) -> pd.DataFrame:
        p = self.parameters
        rho_v = p['rho_v']

        rows = []
        for t in range(periods):
            v_t = shock_size * (rho_v ** t)
            x_t = self._psi_xv * v_t
            pi_t = self._psi_piv * v_t
            i_t = p['phi_pi'] * pi_t + p['phi_x'] * x_t + v_t
            rows.append({'v': v_t, 'x': x_t, 'pi': pi_t, 'i': i_t})

        return pd.DataFrame(rows)

    def solve(self, periods: int = 40, **kwargs) -> pd.DataFrame:
        shock_size = kwargs.get('shock_size', 1.0)
        self.results = self.impulse_response(shock_size=shock_size, periods=periods)
        self.results.index.name = 'period'
        return self.results

    def check_determinacy(self) -> bool:
        """Taylor principle: phi_pi + (1-beta)/kappa * phi_x > 1"""
        p = self.parameters
        return p['phi_pi'] + (1 - p['beta']) / p['kappa'] * p['phi_x'] > 1

    def get_steady_state(self) -> Dict[str, float]:
        return {'x': 0.0, 'pi': 0.0, 'i': 0.0, 'v': 0.0}


if __name__ == "__main__":
    print("=" * 70)
    print("Basic New Keynesian 3-Equation Model (Gali 2015)")
    print("=" * 70)

    model = BasicNK()
    print(f"\n{model.summary()}")
    print(f"Determinacy: {model.check_determinacy()}")
    print(f"Policy coefficients: psi_xv = {model._psi_xv:.4f}, psi_piv = {model._psi_piv:.4f}")

    irf = model.solve(periods=20, shock_size=0.25)
    print(f"\nIRF to 25bp monetary policy shock:")
    print(irf[['v', 'x', 'pi', 'i']].head(10).to_string())

    print("\n--- Indeterminacy check: passive Taylor rule ---")
    passive = BasicNK(phi_pi=0.8, phi_x=0.0)
    print(f"phi_pi=0.8: Determinate = {passive.check_determinacy()}")

    aggressive = BasicNK(phi_pi=2.0, phi_x=1.0)
    print(f"phi_pi=2.0, phi_x=1.0: Determinate = {aggressive.check_determinacy()}")

    print("\nBasic NK model test complete!")
