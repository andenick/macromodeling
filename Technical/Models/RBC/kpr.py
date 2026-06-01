"""
King-Plosser-Rebelo (1988) RBC with Asset Pricing
=====================================================

Extends basic RBC with equity pricing via the stochastic discount factor.

q_t = E_t[m_{t+1} * (q_{t+1} + d_{t+1})]
m_{t+1} = beta * (c_{t+1}/c_t)^{-sigma}
d_t = alpha * Y_t / K_t * K_t - I_t  (dividends = profits - investment)

Reference: King, Plosser & Rebelo (1988) JME
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class KPR(MacroModel):

    tradition = "RBC"
    OUTPUT_MAP = {
        'output': 'Y',
        'employment': None,
        'inflation': None,
        'interest_rate': 'rf',
        'distribution': None,
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="KPR (1988)",
            tradition="RBC",
            source_reference="King, Plosser & Rebelo (1988) Journal of Monetary Economics",
            has_prices=False,
            has_money=False,
            has_expectations=True,
            has_inventory=False,
            has_open_economy=False,
            solution_method="simulation",
            equations=[
                ModelEquation("KPR.1", r"Y_t = A_t K_t^\alpha",
                              "Cobb-Douglas production with TFP shock A_t", ["Y", "K"]),
                ModelEquation("KPR.2", r"\ln A_t = \rho \ln A_{t-1} + \varepsilon_t",
                              "AR(1) technology process", ["A"]),
                ModelEquation("KPR.3", r"m_{t+1} = \beta (C_{t+1}/C_t)^{-\sigma}",
                              "Stochastic discount factor", ["m", "C"]),
                ModelEquation("KPR.4", r"q_t = E_t[m_{t+1}(q_{t+1} + d_{t+1})]",
                              "Equity price recursion via SDF", ["r_equity", "m"]),
                ModelEquation("KPR.5", r"K_{t+1} = (1-\delta)K_t + I_t",
                              "Capital accumulation", ["K", "I"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined', 'forward_expectations'],
        )

    def __init__(self, alpha=0.33, beta=0.99, delta=0.025, sigma=1.5,
                 rho=0.95, sigma_eps=0.007):
        super().__init__(name="KPR (1988)", description="RBC with production-based asset pricing")
        for k, v in dict(alpha=alpha, beta=beta, delta=delta, sigma=sigma,
                         rho=rho, sigma_eps=sigma_eps).items():
            self.set_parameter(k, v)
        self.setup_model()

    def setup_model(self) -> None:
        for n, d in [('Y','Output'), ('C','Consumption'), ('I','Investment'),
                     ('K','Capital'), ('A','TFP'), ('r_equity','Equity return'),
                     ('rf','Risk-free rate'), ('equity_premium','Equity premium'),
                     ('m','SDF')]:
            self.add_variable(n, d, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        rk = 1/p['beta'] - (1-p['delta'])
        KL = (p['alpha'] / rk) ** (1/(1-p['alpha']))
        Y = KL ** p['alpha']
        K = KL
        I = p['delta'] * K
        C = Y - I
        rf = 1/p['beta'] - 1
        return {'Y': Y, 'C': C, 'I': I, 'K': K, 'A': 1.0,
                'r_equity': rf, 'rf': rf, 'equity_premium': 0.0, 'm': p['beta']}

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        seed = kwargs.get('seed', 42)
        rng = np.random.default_rng(seed)
        ss = self.get_steady_state()

        eps = rng.normal(0, p['sigma_eps'], periods)
        log_A = np.zeros(periods)
        for t in range(1, periods):
            log_A[t] = p['rho'] * log_A[t-1] + eps[t]

        K = np.zeros(periods); Y = np.zeros(periods)
        C = np.zeros(periods); I = np.zeros(periods)
        r_eq = np.zeros(periods); rf = np.zeros(periods)
        m_sdf = np.zeros(periods); ep = np.zeros(periods)

        K[0] = ss['K']
        for t in range(periods):
            A_t = np.exp(log_A[t])
            Y[t] = A_t * K[t] ** p['alpha']
            C[t] = (ss['C'] / ss['Y']) * Y[t]
            I[t] = Y[t] - C[t]
            if t > 0:
                m_sdf[t] = p['beta'] * (C[t] / C[t-1]) ** (-p['sigma'])
                rk = p['alpha'] * Y[t] / K[t]
                r_eq[t] = rk + (1 - p['delta']) - 1
                rf[t] = 1 / m_sdf[t] - 1 if m_sdf[t] > 0 else ss['rf']
                ep[t] = r_eq[t] - rf[t]
            if t < periods - 1:
                K[t+1] = (1 - p['delta']) * K[t] + I[t]

        self.results = pd.DataFrame({
            'Y': Y, 'C': C, 'I': I, 'K': K, 'A': np.exp(log_A),
            'r_equity': r_eq, 'rf': rf, 'equity_premium': ep, 'm': m_sdf
        })
        self.results.index.name = 'period'
        return self.results


if __name__ == "__main__":
    print("=" * 70)
    print("KPR (1988) — RBC with Asset Pricing")
    print("=" * 70)
    m = KPR()
    ss = m.get_steady_state()
    print(f"SS: Y={ss['Y']:.4f}, rf={ss['rf']*100:.2f}%")
    r = m.solve(periods=200)
    print(f"Avg equity return: {r['r_equity'].iloc[1:].mean()*100:.2f}%")
    print(f"Avg risk-free rate: {r['rf'].iloc[1:].mean()*100:.2f}%")
    print(f"Avg equity premium: {r['equity_premium'].iloc[1:].mean()*400:.2f}bp (annualised)")
    print("KPR test complete!")
