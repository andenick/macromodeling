"""
Financialization Model (Hein 2012)
====================================

Post-Kaleckian model with shareholder value orientation.
Firms distribute dividends, pay interest on debt. Investment depends on
retained profits. Three regimes: debt-led, debt-burdened, finance-led.

u* = v * (gamma_0 - gamma_f * i * d) / (sf * h * (1-gamma_f) - gamma_u * v)
g* = gamma_0 + gamma_u * u* + gamma_f * (sf * h * u*/v - i * d)

Reference: Hein (2012) The Macroeconomics of Finance-Dominated Capitalism
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class Financialization(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'u', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': 'lambda_W',
    }

    def __init__(self, gamma_0=0.03, gamma_u=0.05, gamma_f=0.3,
                 sf=0.6, h=0.4, v=3.0, i_rate=0.04, d=0.5):
        super().__init__(name="Financialization", description="Finance-dominated capitalism (Hein 2012)")
        for k, val in dict(gamma_0=gamma_0, gamma_u=gamma_u, gamma_f=gamma_f,
                           sf=sf, h=h, v=v, i_rate=i_rate, d=d).items():
            self.set_parameter(k, val)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('u','Utilisation'), ('g','Growth'), ('r','Profit rate'),
                     ('rf','Retained profit rate'), ('d','Debt ratio')]:
            self.add_variable(n, d, var_type='endogenous')

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Financialization", tradition="Kaleckian",
            source_reference="Hein (2012) The Macroeconomics of Finance-Dominated Capitalism",
            equations=[
                ModelEquation("H.1", r"r = hu/v", "Profit rate", ["r","h","u","v"]),
                ModelEquation("H.2", r"g = \gamma_0 + \gamma_u u + \gamma_f r_f", "Investment/growth", ["g","u","rf"]),
                ModelEquation("H.3", r"r_f = s_f r - id", "Retained profits", ["rf"], "Hein eq 4.5"),
                ModelEquation("H.4", r"\dot\lambda_W = \delta s_R(hu/v + i\lambda_W) - g\lambda_W", "Debt dynamics", ["lambda_W"], "Hein eq 5.18"),
                ModelEquation("H.5", r"\tau_W = \lambda_W / [(1-h)u/v]", "Debt service burden", ["tau_W"], "Hein eq 5.17"),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'class_saving', 'financial_fragility', 'credit_rationing'],
        )

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        denom = p['sf'] * p['h'] * (1 - p['gamma_f']) / p['v'] - p['gamma_u']
        if denom <= 0:
            raise ValueError("Stability condition violated")
        u = (p['gamma_0'] - p['gamma_f'] * p['i_rate'] * p['d']) / denom * p['v']
        r = p['h'] * u / p['v']
        rf = p['sf'] * r - p['i_rate'] * p['d']
        g = p['gamma_0'] + p['gamma_u'] * u + p['gamma_f'] * rf
        return {'u': u, 'g': g, 'r': r, 'rf': rf, 'd': p['d']}

    def classify_regime(self) -> str:
        p = self.parameters
        denom = p['sf'] * p['h'] * (1-p['gamma_f']) - p['gamma_u'] * p['v']
        du_di = -p['gamma_f'] * p['d'] * p['v'] / denom
        du_dd = -p['gamma_f'] * p['i_rate'] * p['v'] / denom
        if du_di > 0 and du_dd > 0:
            return "debt-led"
        elif du_di < 0 and du_dd < 0:
            return "debt-burdened"
        else:
            return "mixed"

    def classify_country_type(self, nx: float = 0.0, lambda_W: float = 0.0) -> str:
        """Hein Ch 6 country typology: debt-led consumption boom, export-led mercantilist, domestic demand-led."""
        if nx < -0.01 and lambda_W > 0.3:
            return "debt-led consumption boom"
        elif nx > 0.01:
            return "export-led mercantilist"
        else:
            return "domestic demand-led"

    def minsky_posture(self, lambda_W: float = 0.3) -> Dict[str, float]:
        """Compute Minsky financial posture from Hein eq 5.17."""
        ss = self.get_steady_state()
        p = self.parameters
        tau_W = lambda_W / max((1 - p['h']) * ss['u'] / p['v'], 0.001)
        if tau_W < 1.0:
            posture = "hedge"
        elif tau_W < p['i_rate'] / max(ss['r'], 0.001):
            posture = "speculative"
        else:
            posture = "ponzi"
        return {'tau_W': tau_W, 'posture': posture, 'lambda_W': lambda_W}

    def solve(self, periods: int = 100, **kwargs) -> pd.DataFrame:
        """Dynamic simulation with household debt accumulation (Hein eqs 5.18-5.22)."""
        p = self.parameters
        delta = kwargs.get('delta', 0.1)
        s_R = kwargs.get('s_R', 0.3)
        lambda_W_0 = kwargs.get('lambda_W_0', 0.2)

        v_out = {n: np.zeros(periods) for n in ['u', 'g', 'r', 'rf', 'd', 'lambda_W', 'tau_W']}

        ss = self.get_steady_state()
        for k in ['u', 'g', 'r', 'rf', 'd']:
            v_out[k][0] = ss[k]
        v_out['lambda_W'][0] = lambda_W_0

        for t in range(1, periods):
            u_prev = v_out['u'][t-1]
            lw = v_out['lambda_W'][t-1]

            u_t = ss['u'] - 0.5 * (lw - lambda_W_0) * p['i_rate']
            u_t = max(u_t, 0.01)

            r_t = p['h'] * u_t / p['v']
            rf_t = p['sf'] * r_t - p['i_rate'] * p['d']
            g_t = p['gamma_0'] + p['gamma_u'] * u_t + p['gamma_f'] * rf_t

            # Hein eq 5.18: debt-capital ratio evolution
            lw_dot = delta * s_R * (p['h'] * u_t / p['v'] + p['i_rate'] * lw) - g_t * lw
            v_out['lambda_W'][t] = max(lw + lw_dot, 0)

            v_out['u'][t] = u_t
            v_out['g'][t] = g_t
            v_out['r'][t] = r_t
            v_out['rf'][t] = rf_t
            v_out['d'][t] = p['d']
            v_out['tau_W'][t] = v_out['lambda_W'][t] / max((1-p['h']) * u_t / p['v'], 0.001)

        self.results = pd.DataFrame(v_out)
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("Financialization Model (Hein 2012)")
    print("=" * 70)
    m = Financialization()
    ss = m.get_steady_state()
    print(f"SS: u={ss['u']:.4f}, g={ss['g']:.4f}, rf={ss['rf']:.4f}")
    print(f"Regime: {m.classify_regime()}")

    print("\n--- Effect of rising interest rate ---")
    for i in [0.02, 0.04, 0.06, 0.08]:
        m2 = Financialization(i_rate=i)
        ss2 = m2.get_steady_state()
        print(f"  i={i:.2f}: u={ss2['u']:.3f}, g={ss2['g']:.4f}, regime={m2.classify_regime()}")
    print("Financialization test complete!")
