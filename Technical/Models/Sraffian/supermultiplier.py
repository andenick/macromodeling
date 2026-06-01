"""
Sraffian Supermultiplier Model
================================

Serrano (1995), Lavoie (2022) Ch 6.5.8.
Demand-led growth driven by autonomous consumption. Investment fully adjusts
to bring capacity utilisation back to the normal rate in the long run.

Key difference from Kaleckian models: in the long run, capacity utilisation
returns to the normal rate and growth equals the growth rate of autonomous demand.
Income distribution has only transitory effects.

Equations (continuous time, Euler discretisation):
    r = pi * u                          (profit rate)
    s = -z + sr * r                     (saving rate)
    c = u - s                           (consumption rate)
    g = g0 + g1 * (u - un)             (investment rate)
    u = c + g                           (goods market equilibrium)
    dg0/dt = mu * (g - g0)             (expected growth adjustment)
    dz/dt = z * (gz - g)               (autonomous demand dynamics)

Reference: DIY-Macro-Sim (Prante & Kohler), Lavoie (2022) Ch 6.5.8
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class SraffianSupermultiplier(MacroModel):

    tradition = "Sraffian"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Sraffian Supermultiplier", tradition="Sraffian",
            source_reference="Serrano (1995), Freitas & Serrano (2015)",
            equations=[
                ModelEquation("SSM.1", r"g_z = \bar{g}_z", "Autonomous demand growth (exogenous)", ["g_z"]),
                ModelEquation("SSM.2", r"g = \gamma(u - u_n) + g_z", "Investment adjusts to demand", ["g","u"]),
                ModelEquation("SSM.3", r"u = v(c + g + z)/K", "Capacity utilization", ["u"]),
                ModelEquation("SSM.4", r"u^* = u_n", "Long-run normal utilization", ["u"]),
                ModelEquation("SSM.5", r"g^* = g_z", "Long-run growth = autonomous demand growth", ["g"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined'],
        )
    OUTPUT_MAP = {
        'output': 'u',
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': 'v',
    }

    def __init__(
        self,
        pi: float = 0.35,   # profit share
        sr: float = 0.80,   # propensity to save out of profits
        g1: float = 0.20,   # investment sensitivity to utilisation gap
        un: float = 0.75,   # normal rate of capacity utilisation
        mu: float = 0.08,   # adjustment speed of expected growth
        gz: float = 0.02,   # growth rate of autonomous demand
    ):
        super().__init__(
            name="Sraffian Supermultiplier",
            description="Demand-led growth with normal utilisation (Serrano 1995)"
        )
        self.set_parameter('pi', pi)
        self.set_parameter('sr', sr)
        self.set_parameter('g1', g1)
        self.set_parameter('un', un)
        self.set_parameter('mu', mu)
        self.set_parameter('gz', gz)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('u', 'Capacity utilisation'), ('g', 'Growth rate'),
            ('g0', 'Expected growth rate'), ('z', 'Autonomous demand rate'),
            ('s', 'Saving rate'), ('c', 'Consumption rate'), ('r', 'Profit rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        u_ss = p['un']
        g_ss = p['gz']
        r_ss = p['pi'] * u_ss
        z_ss = p['sr'] * r_ss - g_ss
        s_ss = g_ss
        c_ss = u_ss - s_ss
        return {'u': u_ss, 'g': g_ss, 'g0': g_ss, 'z': z_ss,
                's': s_ss, 'c': c_ss, 'r': r_ss}

    def solve(self, periods: int = 1000, **kwargs) -> pd.DataFrame:
        p = self.parameters
        dt = kwargs.get('dt', 0.1)
        shock_period = kwargs.get('shock_period', None)
        shock_params = kwargs.get('shock_params', {})

        ss = self.get_steady_state()
        u = np.zeros(periods); g = np.zeros(periods)
        g0 = np.zeros(periods); z = np.zeros(periods)
        s = np.zeros(periods); c = np.zeros(periods); r = np.zeros(periods)

        u[0] = ss['u']; g[0] = ss['g']; g0[0] = ss['g0']; z[0] = ss['z']
        r[0] = ss['r']; s[0] = ss['s']; c[0] = ss['c']

        # Pre-fill state variables for t=1 from t=0 dynamics
        if periods > 1:
            g0[1] = g0[0] + dt * p['mu'] * (g[0] - g0[0])
            z[1] = z[0] + dt * z[0] * (p['gz'] - g[0])

        pi_t = np.full(periods, p['pi'])
        gz_t = np.full(periods, p['gz'])
        un_t = np.full(periods, p['un'])

        if shock_period is not None:
            for key, val in shock_params.items():
                if key == 'pi': pi_t[shock_period:] = val
                elif key == 'gz': gz_t[shock_period:] = val
                elif key == 'un': un_t[shock_period:] = val

        for t in range(1, periods):
            # Solve for u analytically from the simultaneous system:
            # u = c + g, c = u - s, s = -z + sr*pi*u, g = g0 + g1*(u - un)
            # => u = (u - (-z + sr*pi*u)) + (g0 + g1*(u - un))
            # => u = u + z - sr*pi*u + g0 + g1*u - g1*un
            # => 0 = z - sr*pi*u + g0 + g1*u - g1*un
            # => u*(sr*pi - g1) = z + g0 - g1*un
            denom = p['sr'] * pi_t[t] - p['g1']
            if abs(denom) < 1e-12:
                u[t] = u[t-1]
            else:
                u[t] = (z[t] + g0[t] - p['g1'] * un_t[t]) / denom

            r[t] = pi_t[t] * u[t]
            s[t] = -z[t] + p['sr'] * r[t]
            c[t] = u[t] - s[t]
            g[t] = g0[t] + p['g1'] * (u[t] - un_t[t])

            # State variable dynamics (Euler step)
            dg0 = p['mu'] * (g[t] - g0[t])
            dz = z[t] * (gz_t[t] - g[t])

            if t < periods - 1:
                g0[t+1] = g0[t] + dt * dg0
                z[t+1] = z[t] + dt * dz

        self.results = pd.DataFrame({
            'u': u, 'g': g, 'g0': g0, 'z': z, 's': s, 'c': c, 'r': r
        })
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Sraffian Supermultiplier (Serrano 1995)")
    print("=" * 70)

    model = SraffianSupermultiplier()
    ss = model.get_steady_state()
    print(f"\nSteady state: u*={ss['u']:.3f}, g*={ss['g']:.3f}, z*={ss['z']:.4f}")

    results = model.solve(periods=500, dt=0.1)
    final = results.iloc[-1]
    print(f"Simulation final: u={final['u']:.3f}, g={final['g']:.3f}")
    assert abs(final['u'] - ss['u']) < 0.01, "Should stay at SS without shock"

    print("\n--- Shock: autonomous demand growth gz rises 0.02 -> 0.03 ---")
    r2 = model.solve(periods=1000, dt=0.1, shock_period=50, shock_params={'gz': 0.03})
    print(f"  Pre-shock (t=49):  u={r2.loc[49,'u']:.3f}, g={r2.loc[49,'g']:.4f}")
    print(f"  Post-shock (t=999): u={r2.loc[999,'u']:.3f}, g={r2.loc[999,'g']:.4f}")
    print(f"  (should converge to u=0.75, g=0.03)")

    print("\n--- Shock: profit share rises 0.35 -> 0.40 ---")
    r3 = model.solve(periods=1000, dt=0.1, shock_period=50, shock_params={'pi': 0.40})
    print(f"  Pre-shock (t=49):  u={r3.loc[49,'u']:.3f}, g={r3.loc[49,'g']:.4f}")
    print(f"  Post-shock (t=999): u={r3.loc[999,'u']:.3f}, g={r3.loc[999,'g']:.4f}")
    print(f"  (should return to u=0.75, g=0.02 — distribution has no long-run effect)")

    print("\nSraffian Supermultiplier test complete!")
