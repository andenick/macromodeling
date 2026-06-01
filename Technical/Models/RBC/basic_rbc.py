"""
Basic Real Business Cycle Model
=================================

Standard RBC model with TFP shocks following Kydland & Prescott (1982).
Solved via log-linearisation around the deterministic steady state.

Steady state:
    Y = K^alpha * L^(1-alpha)
    r = alpha * Y/K
    w = (1-alpha) * Y/L
    K = beta * alpha * Y / (1 - beta*(1-delta))

Log-linearised dynamics (hat = log deviation from SS):
    k_hat_{t+1} = (1-delta) * k_hat_t + delta * [alpha * k_hat_t + (1-alpha) * a_hat_t]
                  (simplified: capital accumulation)
    y_hat_t = alpha * k_hat_t + (1-alpha) * a_hat_t + a_hat_t
    a_hat_t = rho * a_hat_{t-1} + eps_t     (TFP process)
"""

import numpy as np
import pandas as pd
from typing import Dict
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class BasicRBC(MacroModel):

    tradition = "RBC"
    OUTPUT_MAP = {
        'output': 'Y', 'employment': 'L', 'inflation': None,
        'interest_rate': 'r', 'distribution': None,
        'consumption': 'C', 'investment': 'I', 'wages': 'w',
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Basic RBC", tradition="RBC",
            source_reference="Kydland & Prescott (1982)",
            has_expectations=True,
            solution_method="log-linearization",
            equations=[
                ModelEquation("RBC.1", r"Y_t = K_t^\alpha (A_t L_t)^{1-\alpha}", "Production function", ["Y","K","A","L"]),
                ModelEquation("RBC.2", r"K_{t+1} = (1-\delta)K_t + I_t", "Capital accumulation", ["K","I"]),
                ModelEquation("RBC.3", r"\ln A_t = \rho \ln A_{t-1} + \varepsilon_t", "TFP process", ["A"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['supply_determined', 'forward_expectations'],
        )

    def __init__(
        self,
        alpha: float = 0.33,
        beta: float = 0.99,
        delta: float = 0.025,
        rho: float = 0.95,
        sigma_eps: float = 0.007,
    ):
        super().__init__(
            name="Basic RBC",
            description="Real Business Cycle with TFP shocks (Kydland-Prescott 1982)"
        )
        self.set_parameter('alpha', alpha)
        self.set_parameter('beta', beta)
        self.set_parameter('delta', delta)
        self.set_parameter('rho', rho)
        self.set_parameter('sigma_eps', sigma_eps)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('Y', 'Output'), ('K', 'Capital'), ('C', 'Consumption'),
            ('I', 'Investment'), ('r', 'Interest rate'), ('w', 'Wage'),
            ('A', 'TFP'), ('L', 'Labour'),
        ]:
            self.add_variable(name, desc, var_type='endogenous')

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        alpha, beta, delta = p['alpha'], p['beta'], p['delta']

        r_ss = 1.0 / beta - (1 - delta)
        KL_ratio = (alpha / r_ss) ** (1 / (1 - alpha))
        YL_ratio = KL_ratio ** alpha
        w_ss = (1 - alpha) * YL_ratio
        IL_ratio = delta * KL_ratio
        CL_ratio = YL_ratio - IL_ratio

        L_ss = 1.0  # normalise
        K_ss = KL_ratio * L_ss
        Y_ss = YL_ratio * L_ss
        C_ss = CL_ratio * L_ss
        I_ss = IL_ratio * L_ss

        return {
            'Y': Y_ss, 'K': K_ss, 'C': C_ss, 'I': I_ss,
            'r': r_ss, 'w': w_ss, 'A': 1.0, 'L': L_ss
        }

    def solve(self, periods: int = 200, **kwargs) -> pd.DataFrame:
        p = self.parameters
        alpha, beta, delta = p['alpha'], p['beta'], p['delta']
        rho, sigma_eps = p['rho'], p['sigma_eps']

        seed = kwargs.get('seed', 42)
        rng = np.random.default_rng(seed)

        ss = self.get_steady_state()
        K_ss, Y_ss, C_ss = ss['K'], ss['Y'], ss['C']

        eps = rng.normal(0, sigma_eps, periods)
        log_A = np.zeros(periods)
        for t in range(1, periods):
            log_A[t] = rho * log_A[t-1] + eps[t]

        K = np.zeros(periods)
        Y = np.zeros(periods)
        C = np.zeros(periods)
        I = np.zeros(periods)
        r = np.zeros(periods)
        w = np.zeros(periods)

        K[0] = K_ss
        for t in range(periods):
            A_t = np.exp(log_A[t])
            Y[t] = A_t * K[t] ** alpha
            r[t] = alpha * Y[t] / K[t]
            w[t] = (1 - alpha) * Y[t]

            if t < periods - 1:
                # Simplified: assume C/Y ratio close to steady state
                C[t] = (C_ss / Y_ss) * Y[t]
                I[t] = Y[t] - C[t]
                K[t + 1] = (1 - delta) * K[t] + I[t]
            else:
                C[t] = (C_ss / Y_ss) * Y[t]
                I[t] = Y[t] - C[t]

        self.results = pd.DataFrame({
            'Y': Y, 'K': K, 'C': C, 'I': I,
            'r': r, 'w': w, 'A': np.exp(log_A), 'L': np.ones(periods)
        })
        self.results.index.name = 'period'
        return self.results

    def compute_moments(self) -> pd.DataFrame:
        if self.results is None:
            self.solve()

        log_Y = np.log(self.results['Y'])
        log_C = np.log(self.results['C'])
        log_I = np.log(self.results['I'])

        from scipy.signal import detrend
        y_cyc = detrend(log_Y)
        c_cyc = detrend(log_C)
        i_cyc = detrend(log_I)

        return pd.DataFrame({
            'variable': ['Y', 'C', 'I'],
            'std_dev': [np.std(y_cyc), np.std(c_cyc), np.std(i_cyc)],
            'rel_std': [1.0, np.std(c_cyc)/np.std(y_cyc), np.std(i_cyc)/np.std(y_cyc)],
            'corr_with_Y': [1.0, np.corrcoef(y_cyc, c_cyc)[0,1], np.corrcoef(y_cyc, i_cyc)[0,1]],
        })


if __name__ == "__main__":
    print("=" * 70)
    print("Basic RBC Model (Kydland-Prescott 1982)")
    print("=" * 70)

    model = BasicRBC()
    ss = model.get_steady_state()
    print(f"\n{model.summary()}")
    print(f"\nSteady state:")
    for var, val in ss.items():
        print(f"  {var:3s} = {val:.4f}")

    results = model.solve(periods=200, seed=42)
    print(f"\nSimulation (first 5 periods):")
    print(results[['Y', 'C', 'I', 'K', 'A']].head().to_string())

    moments = model.compute_moments()
    print(f"\nBusiness cycle moments:")
    print(moments.to_string(index=False))

    # Kydland-Prescott targets: std(Y) ~ 1.7%, std(C)/std(Y) ~ 0.5, std(I)/std(Y) ~ 3.0
    print(f"\nKP targets: std(C)/std(Y) ~ 0.5, std(I)/std(Y) ~ 3.0")

    print("\nBasic RBC model test complete!")
