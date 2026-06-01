"""
Carroll (1997) Buffer-Stock Consumption Model
================================================

Infinite-horizon consumption-savings with transitory + permanent income shocks.
Concave consumption function with "target" wealth-to-income ratio.
Solved via Endogenous Grid Method (EGM).

Reference: Carroll (1997), HARK ConsIndShockModel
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
def egm_solve(grid_m, R, beta, sigma, sigma_perm, sigma_tran, n_shocks, max_iter):
    """Solve buffer-stock problem via EGM on normalised cash-on-hand grid."""
    Nm = len(grid_m)

    # Discretise shocks (simple 2-point for each)
    perm_shocks = np.array([np.exp(-sigma_perm), np.exp(sigma_perm)])
    tran_shocks = np.array([np.exp(-sigma_tran), np.exp(sigma_tran)])
    n_total = 4  # 2 perm x 2 tran
    weights = np.ones(n_total) / n_total

    c_func = grid_m.copy()  # initial guess: consume everything

    for it in range(max_iter):
        c_old = c_func.copy()

        # EGM: for each end-of-period assets a, find beginning-of-period m
        a_grid = grid_m[1:]  # skip 0

        c_new = np.zeros(Nm)
        c_new[0] = 1e-10  # at m=0, consume almost nothing

        for ia in range(len(a_grid)):
            a = a_grid[ia]
            # Expected marginal utility next period
            E_mu = 0.0
            idx = 0
            for ip in range(2):
                for it_s in range(2):
                    psi = perm_shocks[ip]
                    xi = tran_shocks[it_s]
                    m_next = R * a / psi + xi
                    # Interpolate c(m_next) on current c_func
                    c_next = np.interp(m_next, grid_m, c_old)
                    mu_next = (c_next / psi) ** (-sigma) / psi
                    E_mu += weights[idx] * mu_next
                    idx += 1

            c_egm = (beta * R * E_mu) ** (-1.0 / sigma)
            m_egm = a + c_egm
            # Map back: at m_egm, optimal c = c_egm
            c_new[ia + 1] = c_egm

        # Re-interpolate onto original grid
        m_egm_grid = np.zeros(Nm)
        m_egm_grid[0] = 0.0
        for ia in range(len(a_grid)):
            m_egm_grid[ia + 1] = a_grid[ia] + c_new[ia + 1]

        c_func_new = np.interp(grid_m, m_egm_grid, c_new)
        # Enforce borrowing constraint
        for i in range(Nm):
            c_func_new[i] = min(c_func_new[i], grid_m[i])
            c_func_new[i] = max(c_func_new[i], 1e-10)

        if np.max(np.abs(c_func_new - c_old)) < 1e-8:
            return c_func_new
        c_func = c_func_new

    return c_func


class BufferStock(MacroModel):

    tradition = "HetAgent"
    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Buffer-Stock Consumption",
            tradition="HetAgent",
            source_reference="Carroll (1997) Buffer-Stock Saving and the Life Cycle/Permanent Income Hypothesis",
            has_prices=False,
            has_money=False,
            has_expectations=True,
            has_inventory=False,
            has_open_economy=False,
            solution_method="EGM",
            equations=[
                ModelEquation("CS.1",
                              r"V(m) = \max_c u(c) + \beta E[V(m')]",
                              "Bellman equation on normalised cash-on-hand m = M/P", ["m", "c"]),
                ModelEquation("CS.2",
                              r"m' = R(m - c)/\psi + \xi",
                              "Cash-on-hand transition: psi = permanent shock, xi = transitory shock",
                              ["m", "c"]),
                ModelEquation("CS.3",
                              r"c_{EGM} = (\beta R \cdot E[u'(c(m'))])^{-1/\sigma}",
                              "EGM Euler equation inverted for optimal consumption", ["c"]),
                ModelEquation("CS.4",
                              r"m^* : c(m^*) = m^* - m^* \cdot (R-1)/R",
                              "Target cash-on-hand: where saving equals wealth maintenance",
                              ["m", "c"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['heterogeneous_agents', 'forward_expectations'],
        )

    def __init__(
        self,
        beta: float = 0.96,
        R: float = 1.03,
        sigma: float = 2.0,
        sigma_perm: float = 0.1,
        sigma_tran: float = 0.1,
        Nm: int = 200,
        m_max: float = 20.0,
    ):
        super().__init__(
            name="Buffer-Stock Consumption",
            description="Consumption-savings with income risk (Carroll 1997)"
        )
        self.set_parameter('beta', beta)
        self.set_parameter('R', R)
        self.set_parameter('sigma', sigma)
        self.set_parameter('sigma_perm', sigma_perm)
        self.set_parameter('sigma_tran', sigma_tran)
        self.Nm = Nm
        self.m_max = m_max
        self.grid_m = np.linspace(0, m_max, Nm)
        self.grid_m[0] = 1e-6
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('m', 'Cash-on-hand / permanent income'),
            ('c', 'Consumption / permanent income'),
            ('MPC', 'Marginal propensity to consume'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def solve(self, periods: int = 1, **kwargs) -> pd.DataFrame:
        p = self.parameters
        max_iter = kwargs.get('max_iter', 500)

        c_func = egm_solve(
            self.grid_m, p['R'], p['beta'], p['sigma'],
            p['sigma_perm'], p['sigma_tran'], 4, max_iter,
        )

        self._c_func = c_func

        # Compute MPC = dc/dm
        dm = np.diff(self.grid_m)
        dc = np.diff(c_func)
        mpc = np.zeros(self.Nm)
        mpc[1:] = dc / dm
        mpc[0] = mpc[1]

        self.results = pd.DataFrame({
            'm': self.grid_m, 'c': c_func, 'MPC': mpc,
        })
        self.results.index.name = 'grid_point'
        return self.results

    def get_steady_state(self) -> Dict[str, float]:
        if self.results is None:
            self.solve()
        c_func = self._c_func
        # Target: m* where c(m*) = m* - m* / R + 1 (i.e., savings = wealth maintenance)
        # Approximate: find m where c(m) crosses the 45-degree - (R-1)/R * m line
        savings = self.grid_m - c_func
        target_savings = (self.parameters['R'] - 1) / self.parameters['R'] * self.grid_m
        diff = savings - target_savings
        # Find crossing point
        crossings = np.where(np.diff(np.sign(diff)))[0]
        if len(crossings) > 0:
            idx = crossings[0]
            target_m = self.grid_m[idx]
        else:
            target_m = self.grid_m[self.Nm // 2]

        mpc_at_target = np.interp(target_m, self.grid_m, self.results['MPC'].values)
        avg_mpc = np.mean(self.results['MPC'].values[self.Nm // 4:3 * self.Nm // 4])

        return {
            'target_m': target_m,
            'MPC_at_target': mpc_at_target,
            'avg_MPC': avg_mpc,
        }
