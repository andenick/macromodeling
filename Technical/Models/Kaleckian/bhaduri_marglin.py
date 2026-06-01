"""
Bhaduri-Marglin Post-Kaleckian Growth Model
============================================

Wage-led vs profit-led demand and growth regimes.
Based on Bhaduri & Marglin (1990), parameterisation from Hein (2014) Ch. 7.2.2.
Reference implementation: DIY-Macro-Sim (Prante & Kohler).

Equations:
    r = h * u / v                                   (profit rate)
    s = [s_W + (s_Pi - s_W) * h] * u / v            (saving rate)
    c = u / v - s                                    (consumption rate)
    g = g_0 + g_1 * u + g_2 * h                     (investment/growth rate)
    u = v * (c + g)                                  (goods market equilibrium)

Analytical steady state:
    u* = (g_0 + g_2*h) / ([s_W + (s_Pi - s_W)*h]/v - g_1)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class BhaduriMarglin(MacroModel):

    tradition = "Kaleckian"
    OUTPUT_MAP = {
        'output': 'u', 'employment': None, 'inflation': None,
        'interest_rate': None, 'distribution': 'h',
    }
    SHOCK_MAP = {
        'distribution': {'param': 'h', 'relative': False, 'size': 0.01},
        'behavioral': {'param': 'g_0', 'relative': True},
    }

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Bhaduri-Marglin", tradition="Kaleckian",
            source_reference="Bhaduri & Marglin (1990), Hein (2014) Ch. 7.2.2",
            equations=[
                ModelEquation("BM.1", r"r = hu/v", "Profit rate", ["r","h","u","v"]),
                ModelEquation("BM.2", r"s = [s_W + (s_\Pi - s_W)h]u/v", "Saving rate", ["s"]),
                ModelEquation("BM.3", r"g = g_0 + g_1 u + g_2 h", "Investment/growth", ["g","u","h"]),
                ModelEquation("BM.4", r"u^* = v(g_0 + g_2 h)/[s_W + (s_\Pi-s_W)h - g_1 v]", "Equilibrium utilization", ["u"]),
                ModelEquation("BM.5", r"\partial u^*/\partial h \gtrless 0", "Wage-led vs profit-led regime", ["u","h"]),
            ],
            output_variables=self.OUTPUT_MAP,
            mechanisms=['demand_determined', 'class_saving'],
        )

    def __init__(
        self,
        g_0: float = 0.02,
        g_1: float = 0.10,
        g_2: float = 0.10,
        s_W: float = 0.30,
        s_Pi: float = 0.90,
        h: float = 0.20,
        v: float = 3.0,
    ):
        super().__init__(
            name="Bhaduri-Marglin",
            description="Post-Kaleckian distribution and growth model"
        )
        self.set_parameter('g_0', g_0)
        self.set_parameter('g_1', g_1)
        self.set_parameter('g_2', g_2)
        self.set_parameter('s_W', s_W)
        self.set_parameter('s_Pi', s_Pi)
        self.set_parameter('h', h)
        self.set_parameter('v', v)
        self.setup_model()

    def setup_model(self) -> None:
        for name, desc in [
            ('u', 'Capacity utilisation rate'),
            ('g', 'Growth rate of capital'),
            ('r', 'Profit rate'),
            ('s', 'Saving rate'),
            ('c', 'Consumption rate'),
        ]:
            self.add_variable(name, desc, var_type='endogenous', initial_value=1.0)

    def get_steady_state(self) -> Dict[str, float]:
        p = self.parameters
        g_0, g_1, g_2 = p['g_0'], p['g_1'], p['g_2']
        s_W, s_Pi, h, v = p['s_W'], p['s_Pi'], p['h'], p['v']

        denom = (s_W + (s_Pi - s_W) * h) / v - g_1
        if denom <= 0:
            raise ValueError("Keynesian stability condition violated")

        u_star = (g_0 + g_2 * h) / denom
        g_star = g_0 + g_1 * u_star + g_2 * h
        s_star = (s_W + (s_Pi - s_W) * h) * u_star / v
        c_star = u_star / v - s_star
        r_star = h * u_star / v

        return {'u': u_star, 'g': g_star, 'r': r_star, 's': s_star, 'c': c_star}

    def classify_regime(self) -> Tuple[str, str]:
        p = self.parameters
        g_0, g_1, g_2 = p['g_0'], p['g_1'], p['g_2']
        s_W, s_Pi, h, v = p['s_W'], p['s_Pi'], p['h'], p['v']

        denom = (s_W + (s_Pi - s_W) * h) / v - g_1

        du_dh_num = g_2 * (s_W / v - g_1) - g_0 * (s_Pi - s_W) / v
        demand_regime = "wage-led" if du_dh_num < 0 else "profit-led"

        dg_dh = g_1 * (du_dh_num / denom**2) + g_2
        growth_regime = "wage-led" if dg_dh < 0 else "profit-led"

        return demand_regime, growth_regime

    def solve(self, periods: int = 1000, **kwargs) -> pd.DataFrame:
        p = self.parameters
        g_0, g_1, g_2 = p['g_0'], p['g_1'], p['g_2']
        s_W, s_Pi, h, v = p['s_W'], p['s_Pi'], p['h'], p['v']

        u = g = r = c = s = 1.0
        history = []

        for t in range(periods):
            r = h * u / v
            s = (s_W + (s_Pi - s_W) * h) * u / v
            c = u / v - s
            g = g_0 + g_1 * u + g_2 * h
            u = v * (c + g)
            history.append({'u': u, 'g': g, 'r': r, 's': s, 'c': c})

        self.results = pd.DataFrame(history)
        self.results.index.name = 'period'
        return self.results

    def comparative_statics(self, h_values: list) -> pd.DataFrame:
        rows = []
        original_h = self.parameters['h']
        for h_val in h_values:
            self.set_parameter('h', h_val)
            ss = self.get_steady_state()
            demand, growth = self.classify_regime()
            rows.append({
                'h': h_val,
                **ss,
                'demand_regime': demand,
                'growth_regime': growth
            })
        self.set_parameter('h', original_h)
        return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=" * 70)
    print("Bhaduri-Marglin Post-Kaleckian Growth Model")
    print("=" * 70)

    configs = [
        ("WLD/WLG", dict(g_0=0.02, g_1=0.10, g_2=0.10, h=0.2)),
        ("WLD/PLG", dict(g_0=0.02, g_1=0.08, g_2=0.10, h=0.2)),
        ("PLD/PLG", dict(g_0=-0.01, g_1=0.10, g_2=0.10, h=0.2)),
    ]

    for label, params in configs:
        model = BhaduriMarglin(**params)
        ss = model.get_steady_state()
        demand, growth = model.classify_regime()
        print(f"\n--- {label} regime ---")
        print(f"  Demand: {demand}, Growth: {growth}")
        print(f"  u* = {ss['u']:.4f}, g* = {ss['g']:.4f}, r* = {ss['r']:.4f}")

        model.solve(periods=100)
        final = model.results.iloc[-1]
        print(f"  Simulation converged: u = {final['u']:.4f}, g = {final['g']:.4f}")

        ss_check = model.get_steady_state()
        assert abs(final['u'] - ss_check['u']) < 1e-4, "Simulation != analytical"

    print("\n--- Comparative statics: profit share increase ---")
    model = BhaduriMarglin(g_0=0.02, g_1=0.10, g_2=0.10)
    cs = model.comparative_statics([0.1, 0.2, 0.3, 0.4, 0.5])
    print(cs.to_string(index=False))

    print("\nBhaduri-Marglin model test complete!")
