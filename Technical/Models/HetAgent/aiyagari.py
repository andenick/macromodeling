"""
Aiyagari (1994) Incomplete Markets Model
==========================================

Stationary equilibrium in a production economy with heterogeneous agents,
incomplete markets, and idiosyncratic income risk.

Households solve a consumption-savings problem with borrowing constraint.
Firms produce with Cobb-Douglas technology. Interest rate clears capital market.

Solution method: Value Function Iteration on a discrete grid with
Rouwenhorst income process approximation.

Reference: Aiyagari (1994), Quantitative-Macro-Models/Aiyagari/
"""

import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(f=None, **kwargs):
        if f is not None:
            return f
        return lambda fn: fn
import pandas as pd
from typing import Dict, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


@njit
def vfi_iterate(V, grid_a, grid_z, pi, r, w, beta, sigma, Na, Nz):
    """Single VFI iteration over the state space."""
    V_new = np.zeros_like(V)
    pol_idx = np.zeros((Nz, Na), dtype=np.int64)

    for iz in range(Nz):
        for ia in range(Na):
            cash = (1 + r) * grid_a[ia] + w * grid_z[iz]
            best_val = -1e10
            best_idx = 0
            for ia_next in range(Na):
                c = cash - grid_a[ia_next]
                if c <= 0:
                    break
                if sigma == 1.0:
                    u = np.log(c)
                else:
                    u = (c ** (1 - sigma) - 1) / (1 - sigma)
                EV = 0.0
                for jz in range(Nz):
                    EV += pi[iz, jz] * V[jz, ia_next]
                val = u + beta * EV
                if val > best_val:
                    best_val = val
                    best_idx = ia_next
            V_new[iz, ia] = best_val
            pol_idx[iz, ia] = best_idx

    return V_new, pol_idx


@njit
def compute_stationary_distribution(pol_idx, pi, Na, Nz, tol=1e-10, maxiter=5000):
    """Compute stationary distribution via forward iteration."""
    dist = np.ones((Nz, Na)) / (Nz * Na)
    for _ in range(maxiter):
        dist_new = np.zeros((Nz, Na))
        for iz in range(Nz):
            for ia in range(Na):
                ia_next = pol_idx[iz, ia]
                for jz in range(Nz):
                    dist_new[jz, ia_next] += pi[iz, jz] * dist[iz, ia]
        if np.max(np.abs(dist_new - dist)) < tol:
            return dist_new
        dist = dist_new
    return dist


class Aiyagari(MacroModel):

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
            name="Aiyagari (1994)", tradition="HetAgent",
            source_reference="Aiyagari (1994) QJE",
            has_expectations=True,
            solution_method="VFI + bisection",
            equations=[
                ModelEquation("A.1", r"V(a,z) = \max_{a'} u(c) + \beta E[V(a',z')|z]", "Bellman equation", ["V","a","z"]),
                ModelEquation("A.2", r"c + a' = (1+r)a + wz", "Budget constraint", ["c","a","r","w","z"]),
                ModelEquation("A.3", r"r: K^d(r) = K^s(r)", "Capital market clearing", ["r","K"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['heterogeneous_agents', 'forward_expectations', 'supply_determined'],
        )

    def __init__(
        self,
        sigma: float = 2.0,
        beta: float = 0.96,
        delta: float = 0.08,
        alpha: float = 0.36,
        Na: int = 200,
        a_max: float = 50.0,
        Nz: int = 2,
        rho_z: float = 0.5,
        sigma_z: float = 0.2,
    ):
        super().__init__(name="Aiyagari (1994)", description="Incomplete markets, stationary equilibrium")
        self.set_parameter('sigma', sigma)
        self.set_parameter('beta', beta)
        self.set_parameter('delta', delta)
        self.set_parameter('alpha', alpha)
        self.Na = Na
        self.a_max = a_max
        self.Nz = Nz

        # Simple 2-state Markov chain
        self.grid_z = np.array([1 - sigma_z, 1 + sigma_z])
        p = (1 + rho_z) / 2
        self.pi = np.array([[p, 1-p], [1-p, p]])
        self.grid_a = np.linspace(0, a_max, Na)

        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('r', 'Interest rate'), ('w', 'Wage'), ('K', 'Aggregate capital'),
            ('Y', 'Output'), ('K_supply', 'Capital supply from HH'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def k_demand(self, r: float) -> float:
        p = self.parameters
        return ((p['alpha'] / (r + p['delta'])) ** (1 / (1 - p['alpha'])))

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha, beta, delta, sigma = p['alpha'], p['beta'], p['delta'], p['sigma']
        Na, Nz = self.Na, self.Nz

        r_min, r_max = -delta + 0.001, 1/beta - 1 - 0.001
        r_guess = 0.03
        tol_ss = kwargs.get('tol_ss', 1e-3)
        max_iter_ss = kwargs.get('max_iter_ss', 50)
        tol_vfi = kwargs.get('tol_vfi', 1e-6)
        max_iter_vfi = kwargs.get('max_iter_vfi', 500)

        history = []

        for ss_iter in range(max_iter_ss):
            K_d = self.k_demand(r_guess)
            w = (1 - alpha) * K_d ** alpha

            V = np.zeros((Nz, Na))
            for _ in range(max_iter_vfi):
                V_new, pol_idx = vfi_iterate(V, self.grid_a, self.grid_z, self.pi,
                                             r_guess, w, beta, sigma, Na, Nz)
                if np.max(np.abs(V_new - V)) < tol_vfi:
                    break
                V = V_new

            dist = compute_stationary_distribution(pol_idx, self.pi, Na, Nz)
            K_s = np.sum(dist * self.grid_a[np.newaxis, :])
            Y = K_d ** alpha

            history.append({'r': r_guess, 'K_demand': K_d, 'K_supply': K_s,
                           'excess': K_s - K_d, 'w': w, 'Y': Y})

            if abs(K_s - K_d) < tol_ss:
                break

            if K_s > K_d:
                r_max = r_guess
            else:
                r_min = r_guess
            r_guess = (r_min + r_max) / 2

        self._V = V
        self._pol_idx = pol_idx
        self._dist = dist
        self._ss = history[-1]

        self.results = pd.DataFrame(history)
        self.results.index.name = 'iteration'
        return self.results

    def get_steady_state(self) -> Dict[str, float]:
        if not hasattr(self, '_ss'):
            self.solve()
        return self._ss

    def wealth_distribution(self) -> pd.DataFrame:
        if not hasattr(self, '_dist'):
            self.solve()
        marg = self._dist.sum(axis=0)
        return pd.DataFrame({'assets': self.grid_a, 'density': marg})


if __name__ == "__main__":
    print("=" * 70)
    print("Aiyagari (1994) Incomplete Markets Model")
    print("=" * 70)

    model = Aiyagari(Na=200, a_max=50)
    print("\nSolving for stationary equilibrium (VFI + bisection)...")
    results = model.solve(tol_ss=0.5, max_iter_vfi=300)

    ss = model.get_steady_state()
    print(f"\nEquilibrium: r={ss['r']:.4f}, w={ss['w']:.4f}, K={ss['K_demand']:.2f}, Y={ss['Y']:.2f}")
    print(f"Capital market: K_supply={ss['K_supply']:.2f}, K_demand={ss['K_demand']:.2f}, excess={ss['excess']:.2f}")
    print(f"Iterations: {len(results)}")

    wd = model.wealth_distribution()
    print(f"\nWealth distribution: mean={np.sum(wd['assets']*wd['density']):.2f}, "
          f"Gini proxy (top 10% share)={wd.iloc[-20:]['density'].sum()*100:.1f}%")

    print("\nAiyagari model test complete!")
