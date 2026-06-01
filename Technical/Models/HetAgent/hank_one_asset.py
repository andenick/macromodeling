"""
One-Asset HANK Model
======================

Heterogeneous Agent New Keynesian with one liquid asset.
Households solve consumption-savings with idiosyncratic income risk.
Aggregate block: NK production (Calvo pricing), Taylor rule, bond market clearing.

Simplified sequence-space approach: compute steady state via VFI + bisection on r,
then report steady-state aggregates.

Reference: Kaplan, Moll & Violante (2018), econpizza hank_with_comments.yml
"""

import numpy as np
import pandas as pd
from typing import Dict
try:
    from numba import njit
except ImportError:
    def njit(f=None, **kwargs):
        if f is not None:
            return f
        return lambda fn: fn
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


@njit
def egm_step(V, grid_a, grid_z, pi, r, w, n, beta, sigma_c, Na, Nz):
    """Endogenous grid method step for consumption-savings."""
    V_new = np.zeros_like(V)
    c_policy = np.zeros((Nz, Na))
    a_policy = np.zeros((Nz, Na))

    for iz in range(Nz):
        for ia in range(Na):
            cash = (1 + r) * grid_a[ia] + w * n * grid_z[iz]
            best_val = -1e10
            best_c = 0.0
            best_a = 0.0
            for ia_next in range(Na):
                c = cash - grid_a[ia_next]
                if c <= 1e-10:
                    break
                if sigma_c == 1.0:
                    u = np.log(c)
                else:
                    u = (c ** (1 - sigma_c) - 1) / (1 - sigma_c)
                EV = 0.0
                for jz in range(Nz):
                    EV += pi[iz, jz] * V[jz, ia_next]
                val = u + beta * EV
                if val > best_val:
                    best_val = val
                    best_c = c
                    best_a = grid_a[ia_next]
            V_new[iz, ia] = best_val
            c_policy[iz, ia] = best_c
            a_policy[iz, ia] = best_a

    return V_new, c_policy, a_policy


@njit
def forward_distribution(a_policy, grid_a, pi, Na, Nz, tol=1e-10, maxiter=5000):
    """Compute stationary distribution via forward iteration on savings policy."""
    dist = np.ones((Nz, Na)) / (Nz * Na)
    for _ in range(maxiter):
        dist_new = np.zeros((Nz, Na))
        for iz in range(Nz):
            for ia in range(Na):
                a_next = a_policy[iz, ia]
                # Find bracketing grid points
                idx = 0
                for j in range(Na - 1):
                    if grid_a[j + 1] > a_next:
                        idx = j
                        break
                    idx = j
                if idx < Na - 1:
                    weight = (grid_a[idx + 1] - a_next) / max(grid_a[idx + 1] - grid_a[idx], 1e-12)
                    weight = min(max(weight, 0.0), 1.0)
                else:
                    weight = 1.0
                for jz in range(Nz):
                    dist_new[jz, idx] += pi[iz, jz] * dist[iz, ia] * weight
                    if idx < Na - 1:
                        dist_new[jz, idx + 1] += pi[iz, jz] * dist[iz, ia] * (1 - weight)
        if np.max(np.abs(dist_new - dist)) < tol:
            return dist_new
        dist = dist_new
    return dist


class HANKOneAsset(MacroModel):

    tradition = "HetAgent"
    OUTPUT_MAP = {
        'output': 'Y',
        'employment': None,
        'inflation': None,
        'interest_rate': 'r',
        'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="HANK One-Asset", tradition="HetAgent",
            source_reference="Kaplan, Moll & Violante (2018)",
            has_prices=True, has_expectations=True,
            solution_method="VFI + EGM + forward distribution",
            equations=[
                ModelEquation("H.1", r"V(a,z) = \max_{c,a'} u(c) + \beta E[V(a',z')|z]", "Household Bellman", ["V","a","z"]),
                ModelEquation("H.2", r"c + a' = (1+r)a + wn z + transfers", "Budget with idiosyncratic income risk", ["c","a"]),
                ModelEquation("H.3", r"Y = C^{agg}", "Goods market clearing", ["Y","C"]),
                ModelEquation("H.4", r"\pi = \kappa mc + \beta E\pi'", "NK Phillips curve (aggregate)", ["pi"]),
                ModelEquation("H.5", r"i = \phi_\pi\pi + \phi_y y", "Taylor rule", ["i","pi","y"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['heterogeneous_agents', 'forward_expectations', 'central_bank', 'markup_pricing'],
        )

    def __init__(
        self,
        beta: float = 0.98,
        sigma_c: float = 2.0,
        phi_pi: float = 1.5,
        phi_y: float = 0.1,
        kappa: float = 0.05,
        rho_e: float = 0.9,
        Na: int = 50,
        a_max: float = 50.0,
        Nz: int = 4,
        rho_z: float = 0.966,
        sigma_z: float = 0.5,
    ):
        super().__init__(
            name="HANK One-Asset",
            description="Heterogeneous Agent NK, one liquid asset (Kaplan et al 2018)"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('sigma_c', sigma_c)
        self.set_parameter('phi_pi', phi_pi)
        self.set_parameter('phi_y', phi_y)
        self.set_parameter('kappa', kappa)
        self.set_parameter('rho_e', rho_e)
        self.Na = Na
        self.Nz = Nz
        self.a_max = a_max

        # Rouwenhorst income process
        self._build_income_process(Nz, rho_z, sigma_z)
        self.grid_a = np.linspace(0, a_max, Na)
        self.setup_model()

    def _build_income_process(self, N: int, rho: float, sigma: float):
        p = (1 + rho) / 2
        Pi = np.array([[p, 1 - p], [1 - p, p]])
        for n in range(3, N + 1):
            Z = np.zeros((n, n))
            Z[:n-1, :n-1] += p * Pi
            Z[:n-1, 1:n] += (1 - p) * Pi
            Z[1:n, :n-1] += (1 - p) * Pi
            Z[1:n, 1:n] += p * Pi
            Z[1:-1, :] /= 2
            Pi = Z
        self.pi = Pi
        psi = sigma * np.sqrt(N - 1)
        self.grid_z = np.exp(np.linspace(-psi, psi, N))
        self.grid_z /= np.dot(np.linalg.matrix_power(Pi, 100)[0], self.grid_z)

    def setup_model(self) -> None:
        for name, desc in [
            ('r', 'Interest rate'), ('Y', 'Output'), ('C', 'Aggregate consumption'),
            ('B', 'Bonds'), ('w', 'Wage'), ('pi', 'Inflation'), ('i', 'Nominal rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def _euler_residual(self, c_policy: np.ndarray, r: float, w: float, n: float = 1.0) -> float:
        p = self.parameters
        beta, sigma_c = p['beta'], p['sigma_c']
        resid = 0.0
        count = 0
        for iz in range(self.Nz):
            for ia in range(self.Na):
                c = c_policy[iz, ia]
                if c < 1e-10:
                    continue
                EV_marginal = 0.0
                # Find next period asset index
                cash = (1 + r) * self.grid_a[ia] + w * n * self.grid_z[iz]
                a_next = cash - c
                ia_next = min(int(a_next / self.a_max * (self.Na - 1)), self.Na - 1)
                ia_next = max(ia_next, 0)
                for jz in range(self.Nz):
                    c_next = c_policy[jz, ia_next]
                    if c_next > 1e-10:
                        EV_marginal += self.pi[iz, jz] * c_next ** (-sigma_c)
                euler = c ** (-sigma_c) - beta * (1 + r) * EV_marginal
                resid += abs(euler)
                count += 1
        return resid / max(count, 1)

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        beta, sigma_c = p['beta'], p['sigma_c']
        Na, Nz = self.Na, self.Nz
        n = 1.0

        r_min = -0.02
        r_max = 1 / beta - 1 - 0.001
        tol = kwargs.get('tol_ss', 0.5)
        max_iter_vfi = kwargs.get('max_iter_vfi', 300)
        max_iter_ss = kwargs.get('max_iter_ss', 40)

        history = []

        for ss_iter in range(max_iter_ss):
            r_guess = (r_min + r_max) / 2
            w = 1.0  # normalize

            V = np.zeros((Nz, Na))
            for _ in range(max_iter_vfi):
                V_new, c_pol, a_pol = egm_step(V, self.grid_a, self.grid_z, self.pi,
                                                r_guess, w, n, beta, sigma_c, Na, Nz)
                if np.max(np.abs(V_new - V)) < 1e-6:
                    break
                V = V_new

            dist = forward_distribution(a_pol, self.grid_a, self.pi, Na, Nz)
            B_supply = np.sum(dist * self.grid_a[np.newaxis, :])
            C_agg = np.sum(dist * c_pol)
            Y = C_agg
            B_target = 5.0

            history.append({
                'r': r_guess, 'Y': Y, 'C': C_agg, 'B': B_supply,
                'w': w, 'pi': 0.0, 'i': r_guess,
            })

            if abs(B_supply - B_target) < tol:
                break
            if B_supply > B_target:
                r_max = r_guess
            else:
                r_min = r_guess

        self._V = V
        self._c_policy = c_pol
        self._a_policy = a_pol
        self._dist = dist
        self._euler_resid = self._euler_residual(c_pol, r_guess, w, n)

        self.results = pd.DataFrame(history)
        self.results.index.name = 'iteration'
        return self.results

    def get_steady_state(self) -> Dict[str, float]:
        if self.results is None:
            self.solve()
        return self.results.iloc[-1].to_dict()
