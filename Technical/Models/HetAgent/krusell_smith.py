"""
Krusell-Smith (1998) Model
============================

Heterogeneous agents with aggregate uncertainty.
Approximate aggregate law of motion: log(K') = a + b*log(K)
Key result: near-perfect aggregation (ALM R² > 0.99).

Simplified implementation: deterministic SS + simulated aggregate dynamics.

Reference: Krusell & Smith (1998), sequence-jacobian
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
def vfi_ks(V, grid_a, grid_z, pi, r, w, beta, sigma, Na, Nz):
    """VFI for KS household problem at given prices."""
    V_new = np.zeros_like(V)
    a_policy = np.zeros((Nz, Na))
    for iz in range(Nz):
        for ia in range(Na):
            cash = (1 + r) * grid_a[ia] + w * grid_z[iz]
            best_val = -1e10
            best_a = 0.0
            for ia_next in range(Na):
                c = cash - grid_a[ia_next]
                if c <= 1e-10:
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
                    best_a = grid_a[ia_next]
            V_new[iz, ia] = best_val
            a_policy[iz, ia] = best_a
    return V_new, a_policy


@njit
def simulate_panel(a_policy, grid_a, grid_z, pi, N_hh, T, Na, Nz, seed=42):
    """Simulate a panel of households to compute aggregate capital."""
    np.random.seed(seed)
    a_sim = np.zeros((N_hh, T))
    z_idx = np.zeros(N_hh, dtype=np.int64)
    for i in range(N_hh):
        z_idx[i] = i % Nz
        a_sim[i, 0] = grid_a[Na // 4]

    for t in range(1, T):
        for i in range(N_hh):
            # Find nearest grid point for current assets
            ia = 0
            for j in range(Na):
                if grid_a[j] > a_sim[i, t - 1]:
                    break
                ia = j
            a_sim[i, t] = a_policy[z_idx[i], ia]
            # Transition z
            u = np.random.random()
            cum = 0.0
            for jz in range(Nz):
                cum += pi[z_idx[i], jz]
                if u < cum:
                    z_idx[i] = jz
                    break

    K_agg = np.zeros(T)
    for t in range(T):
        K_agg[t] = np.mean(a_sim[:, t])
    return K_agg


class KrusellSmith(MacroModel):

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
            name="Krusell-Smith (1998)",
            tradition="HetAgent",
            source_reference="Krusell & Smith (1998) Journal of Political Economy",
            has_prices=False,
            has_money=False,
            has_expectations=True,
            has_inventory=False,
            has_open_economy=False,
            solution_method="VFI+simulation",
            equations=[
                ModelEquation("KS.1",
                              r"V(a,z;K) = \max_{a'} u(c) + \beta \sum_{z'} \pi(z'|z) V(a',z';K')",
                              "Bellman equation: household value function given idiosyncratic z and aggregate K",
                              ["K", "r", "w"]),
                ModelEquation("KS.2", r"c + a' = (1+r(K,z))a + w(K,z)z",
                              "Budget constraint; r and w derived from firm FOCs", ["K"]),
                ModelEquation("KS.3", r"\ln K' = a_0 + b_0 \ln K",
                              "Aggregate law of motion (ALM): near-perfect R^2 > 0.99", ["K"]),
                ModelEquation("KS.4", r"r = \alpha K^{\alpha-1} - \delta",
                              "Firm FOC: rental rate of capital", ["r", "K"]),
                ModelEquation("KS.5", r"w = (1-\alpha) K^\alpha",
                              "Firm FOC: real wage", ["w", "K"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['heterogeneous_agents', 'forward_expectations', 'supply_determined'],
        )

    def __init__(
        self,
        beta: float = 0.99,
        sigma: float = 1.0,
        alpha: float = 0.11,
        delta: float = 0.025,
        rho_z: float = 0.95,
        sigma_z: float = 0.2,
        Na: int = 100,
        a_max: float = 30.0,
        Nz: int = 2,
    ):
        super().__init__(
            name="Krusell-Smith (1998)",
            description="Heterogeneous agents with aggregate uncertainty"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('alpha', alpha)
        self.set_parameter('delta', delta)
        self.Na = Na
        self.Nz = Nz
        self.a_max = a_max

        self.grid_z = np.array([1 - sigma_z, 1 + sigma_z])
        p_stay = (1 + rho_z) / 2
        self.pi = np.array([[p_stay, 1 - p_stay], [1 - p_stay, p_stay]])
        self.grid_a = np.linspace(0, a_max, Na)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('K', 'Aggregate capital'), ('Y', 'Output'), ('C', 'Consumption'),
            ('r', 'Interest rate'), ('w', 'Wage'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        # Deterministic SS
        r_ss = 1 / p['beta'] - 1
        K_ss = ((r_ss + p['delta']) / p['alpha']) ** (1 / (p['alpha'] - 1))
        Y_ss = K_ss ** p['alpha']
        w_ss = (1 - p['alpha']) * Y_ss
        C_ss = Y_ss - p['delta'] * K_ss
        return {'K': K_ss, 'Y': Y_ss, 'C': C_ss, 'r': r_ss, 'w': w_ss}

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha, beta, delta, sigma = p['alpha'], p['beta'], p['delta'], p['sigma']
        Na, Nz = self.Na, self.Nz
        max_iter_vfi = kwargs.get('max_iter_vfi', 300)
        N_hh = kwargs.get('N_hh', 1000)
        T_sim = kwargs.get('T_sim', periods)

        ss = self.get_steady_state()
        r = ss['r']
        w = ss['w']

        V = np.zeros((Nz, Na))
        for _ in range(max_iter_vfi):
            V_new, a_policy = vfi_ks(V, self.grid_a, self.grid_z, self.pi,
                                      r, w, beta, sigma, Na, Nz)
            if np.max(np.abs(V_new - V)) < 1e-6:
                break
            V = V_new

        K_sim = simulate_panel(a_policy, self.grid_a, self.grid_z, self.pi,
                                N_hh, T_sim, Na, Nz)

        Y_sim = K_sim ** alpha
        C_sim = Y_sim - delta * K_sim
        r_sim = alpha * K_sim ** (alpha - 1) - delta
        w_sim = (1 - alpha) * K_sim ** alpha

        # Estimate ALM: log(K') = a + b*log(K)
        logK = np.log(K_sim[:-1] + 1e-10)
        logK_next = np.log(K_sim[1:] + 1e-10)
        if len(logK) > 10:
            X = np.column_stack([np.ones(len(logK)), logK])
            coeffs = np.linalg.lstsq(X, logK_next, rcond=None)[0]
            predicted = X @ coeffs
            SS_res = np.sum((logK_next - predicted) ** 2)
            SS_tot = np.sum((logK_next - logK_next.mean()) ** 2)
            self._alm_r_squared = 1 - SS_res / max(SS_tot, 1e-10)
            self._alm_coeffs = coeffs
        else:
            self._alm_r_squared = 0.0
            self._alm_coeffs = np.array([0.0, 1.0])

        self._V = V
        self._a_policy = a_policy

        self.results = pd.DataFrame({
            'K': K_sim, 'Y': Y_sim, 'C': C_sim, 'r': r_sim, 'w': w_sim,
        })
        self.results.index.name = 'period'
        return self.results
