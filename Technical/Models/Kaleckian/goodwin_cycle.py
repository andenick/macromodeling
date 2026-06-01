"""
Goodwin Growth Cycle Model
============================

Goodwin (1967) predator-prey model of the business cycle.
Maps Lotka-Volterra dynamics onto wage share and employment rate.

Equations (continuous time, solved via Euler method):
    du/dt = u * [f(v) - alpha - beta]     employment dynamics
    dv/dt = v * [rho(u) - alpha - gamma]  wage share dynamics

where:
    u = employment rate (prey)
    v = wage share (predator)
    f(v) = (1-v)/sigma - alpha - beta - delta   profit-driven accumulation
    rho(u) = linear Phillips curve

Steady state: classical profit squeeze cycle around the fixed point.

Reference: Goodwin (1967), Harvie (2000), DIY-Macro-Sim
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class GoodwinCycle(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'u', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': 'v',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Goodwin Cycle", tradition="Kaleckian",
            source_reference="Goodwin (1967), Harvie (2000)",
            time_structure="continuous",
            equations=[
                ModelEquation("G.1", r"\dot{u}/u = f(v) - \alpha - \beta", "Employment dynamics", ["u","v"]),
                ModelEquation("G.2", r"\dot{v}/v = \rho(u) - \alpha - \gamma", "Wage share dynamics", ["v","u"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'class_saving', 'competing_claims'],
        )

    def __init__(
        self,
        alpha: float = 0.02,    # productivity growth
        beta: float = 0.01,     # labour force growth
        sigma: float = 3.0,     # capital-output ratio
        gamma_w: float = 1.0,   # Phillips curve slope
        rho_0: float = -0.04,   # Phillips curve intercept
    ):
        super().__init__(name="Goodwin Cycle", description="Predator-prey growth cycle (Goodwin 1967)")
        self.set_parameter('alpha', alpha)
        self.set_parameter('beta', beta)
        self.set_parameter('sigma', sigma)
        self.set_parameter('gamma_w', gamma_w)
        self.set_parameter('rho_0', rho_0)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('u', 'Employment rate'), ('v', 'Wage share'),
            ('g', 'Growth rate'), ('r', 'Profit rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        # du/dt = 0 => g = alpha + beta => (1-v)/sigma = alpha + beta
        v_star = 1 - p['sigma'] * (p['alpha'] + p['beta'])
        # dv/dt = 0 => real wage growth = alpha => Phillips curve: rho_0 + gamma_w * u = alpha
        u_star = (p['alpha'] - p['rho_0']) / p['gamma_w']
        g_star = p['alpha'] + p['beta']
        r_star = (1 - v_star) / p['sigma']
        return {'u': u_star, 'v': v_star, 'g': g_star, 'r': r_star}

    def solve(self, periods: int = 500, **kwargs) -> pd.DataFrame:
        p = self.parameters
        dt = kwargs.get('dt', 0.1)

        ss = self.get_steady_state()
        u0 = kwargs.get('u0', ss['u'] * 0.95)
        v0 = kwargs.get('v0', ss['v'] * 1.02)

        u = np.zeros(periods); v = np.zeros(periods)
        g = np.zeros(periods); r = np.zeros(periods)
        u[0] = u0; v[0] = v0

        for t in range(periods - 1):
            r[t] = (1 - v[t]) / p['sigma']
            g[t] = r[t]  # all profits invested
            wage_growth = p['rho_0'] + p['gamma_w'] * u[t]

            du = u[t] * (g[t] - p['alpha'] - p['beta'])
            dv = v[t] * (wage_growth - p['alpha'])

            u[t+1] = u[t] + dt * du
            v[t+1] = v[t] + dt * dv

        r[-1] = (1 - v[-1]) / p['sigma']
        g[-1] = r[-1]

        self.results = pd.DataFrame({'u': u, 'v': v, 'g': g, 'r': r})
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Goodwin Growth Cycle (1967)")
    print("=" * 70)

    model = GoodwinCycle()
    ss = model.get_steady_state()
    print(f"\nSteady state: u*={ss['u']:.4f}, v*={ss['v']:.4f}, g*={ss['g']:.4f}")

    results = model.solve(periods=1000, dt=0.1)
    print(f"\nCycle range: u=[{results['u'].min():.3f}, {results['u'].max():.3f}]")
    print(f"             v=[{results['v'].min():.3f}, {results['v'].max():.3f}]")

    mean_u = results['u'].mean()
    mean_v = results['v'].mean()
    print(f"Time averages: u={mean_u:.4f} (ss={ss['u']:.4f}), v={mean_v:.4f} (ss={ss['v']:.4f})")

    print("\nGoodwin cycle test complete!")
