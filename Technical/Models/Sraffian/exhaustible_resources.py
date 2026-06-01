"""
Exhaustible Resources in Sraffian Framework
=============================================

Based on Kurz & Salvadori (1995) Chapter 12.

The Hotelling rule in Sraffian form: resource royalties must rise
at the ruling profit rate for resource owners to hold stock.
Models the transition from a resource-based economy to a backstop
(solar) technology as the resource depletes.

Key equations (K&S 12.6):
- Royalty: y_{t+1} = (1+r) * y_t
- Stock: z_{t+1} = z_t - C^T * x_{t+1}
- Ultra long-period: backstop price when resource exhausted

Numerical example from K&S Table 12.1:
- Process 1 (solar): energy 1/10, labor 10, output 1
- Process 2 (oil): energy 1/5, oil 1/2, labor 1, output 1
- Initial oil: v=3/4, profit rate r=1

Reference: Kurz & Salvadori (1995) Theory of Production, Ch 12
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))
from framework.base_model import MacroModel


class ExhaustibleResources(MacroModel):

    tradition = "Sraffian"

    def model_card(self):
        from framework.base_model import ModelCard, ModelEquation
        return ModelCard(
            name="Exhaustible Resources", tradition="Sraffian",
            source_reference="Kurz & Salvadori (1995) Ch. 12",
            time_structure="discrete",
            equations=[
                ModelEquation("ER.1", r"p_{oil,t+1} = (1+r)p_{oil,t} - royalty_t", "Hotelling rule: oil price rises at rate of profit", ["p_energy"]),
                ModelEquation("ER.2", r"p_{solar} = c_{solar}", "Backstop price = constant cost", ["cost_solar"]),
                ModelEquation("ER.3", r"stock_{t+1} = stock_t - x_{oil,t}", "Resource depletion", ["stock","x_oil"]),
            ],
            output_variables={'output': None},
            mechanisms=['supply_determined'],
        )

    OUTPUT_MAP = {
        'output': None,
        'employment': None,
        'inflation': None,
        'interest_rate': None,
        'distribution': None,
    }

    def __init__(self, r: float = 1.0, v0: float = 0.75,
                 a_solar: float = 0.1, l_solar: float = 10.0,
                 a_oil_energy: float = 0.2, a_oil_resource: float = 0.5,
                 l_oil: float = 1.0, w: float = 1.0):
        super().__init__(name="Exhaustible Resources",
                         description="Hotelling rule in Sraffian framework (K&S Ch 12)")
        for k, val in dict(r=r, v0=v0, a_solar=a_solar, l_solar=l_solar,
                            a_oil_energy=a_oil_energy, a_oil_resource=a_oil_resource,
                            l_oil=l_oil, w=w).items():
            self.set_parameter(k, val)
        self.setup_model()

    def setup_model(self) -> None:
        for n in ['p_energy', 'royalty', 'stock', 'x_solar', 'x_oil',
                   'cost_solar', 'cost_oil', 'regime']:
            self.add_variable(n, n, var_type='endogenous')

    def backstop_price(self) -> float:
        """Price of energy when only solar operates (ultra long-period)."""
        p = self.parameters
        return (1 + p['r']) * p['a_solar'] * self.backstop_price_iter() + p['w'] * p['l_solar']

    def backstop_price_iter(self) -> float:
        """Iterative solution for backstop energy price: p = [(1+r)*a_solar*p + w*l_solar]."""
        p_params = self.parameters
        r, a, l, w = p_params['r'], p_params['a_solar'], p_params['l_solar'], p_params['w']
        return w * l / (1 - (1 + r) * a)

    def oil_cost(self, royalty: float) -> float:
        """Cost of oil-based energy production."""
        p = self.parameters
        p_energy = self.backstop_price_iter()
        return (1 + p['r']) * (p['a_oil_energy'] * p_energy + p['a_oil_resource'] * royalty) + p['w'] * p['l_oil']

    def solve(self, periods: Optional[int] = None, **kwargs) -> pd.DataFrame:
        p = self.parameters
        r = p['r']

        p_backstop = self.backstop_price_iter()

        # Initial royalty: set so oil is just competitive with solar at t=0
        # At exhaustion time T: royalty_T makes oil_cost = backstop_price
        # Work backward from exhaustion
        max_T = 50
        stock = p['v0']

        # Find exhaustion time by forward simulation
        royalty_0_candidates = np.linspace(0.01, p_backstop, 100)
        best_T = 0
        best_y0 = royalty_0_candidates[0]

        for y0 in royalty_0_candidates:
            s = stock
            for t in range(max_T):
                yt = y0 * (1 + r) ** t
                cost_oil = (1 + r) * (p['a_oil_energy'] * p_backstop + p['a_oil_resource'] * yt) + p['w'] * p['l_oil']
                if cost_oil >= p_backstop:
                    if t > best_T:
                        best_T = t
                        best_y0 = y0
                    break
                s -= p['a_oil_resource']
                if s <= 0:
                    if t > best_T:
                        best_T = t
                        best_y0 = y0
                    break

        T_exhaust = max(best_T, 1)
        if periods is None:
            periods = T_exhaust + 10

        v_out = {n: np.zeros(periods) for n in self.variables}
        v_out['stock'][0] = stock
        v_out['royalty'][0] = best_y0

        for t in range(periods):
            yt = best_y0 * (1 + r) ** t
            v_out['royalty'][t] = yt

            cost_solar = p_backstop
            cost_oil_t = (1 + r) * (p['a_oil_energy'] * p_backstop + p['a_oil_resource'] * yt) + p['w'] * p['l_oil']

            v_out['cost_solar'][t] = cost_solar
            v_out['cost_oil'][t] = cost_oil_t

            if v_out['stock'][t] > 0 and cost_oil_t < cost_solar:
                v_out['x_oil'][t] = 1.0
                v_out['x_solar'][t] = 0.0
                v_out['p_energy'][t] = cost_oil_t
                v_out['regime'][t] = 1.0
                if t < periods - 1:
                    v_out['stock'][t+1] = max(v_out['stock'][t] - p['a_oil_resource'], 0)
            else:
                v_out['x_oil'][t] = 0.0
                v_out['x_solar'][t] = 1.0
                v_out['p_energy'][t] = cost_solar
                v_out['regime'][t] = 0.0
                if t < periods - 1:
                    v_out['stock'][t+1] = v_out['stock'][t]

        self.results = pd.DataFrame(v_out)
        self.results.index.name = 'period'
        return self.results

    def get_steady_state(self) -> Dict[str, float]:
        p_backstop = self.backstop_price_iter()
        return {
            'p_energy_backstop': p_backstop,
            'p_energy_initial': self.results['p_energy'].iloc[0] if self.results is not None else 0,
            'exhaustion_period': int((self.results['regime'] > 0.5).sum()) if self.results is not None else 0,
        }

    def check_hotelling(self) -> float:
        """Verify royalty grows at profit rate r."""
        if self.results is None:
            self.solve()
        r = self.results
        p = self.parameters
        oil_periods = r[r['regime'] > 0.5]
        if len(oil_periods) < 2:
            return 0.0
        growth_rates = oil_periods['royalty'].pct_change().dropna()
        return abs(growth_rates.mean() - p['r'])


if __name__ == "__main__":
    print("=" * 70)
    print("Exhaustible Resources — Sraffian Hotelling (K&S Ch 12)")
    print("=" * 70)

    model = ExhaustibleResources()
    results = model.solve()

    print(f"\nBackstop price (solar only): {model.backstop_price_iter():.2f}")
    ss = model.get_steady_state()
    print(f"Exhaustion period: {ss['exhaustion_period']}")
    print(f"Initial energy price: {results['p_energy'].iloc[0]:.2f}")
    print(f"Final energy price: {results['p_energy'].iloc[-1]:.2f}")
    print(f"Hotelling check (should be ~0): {model.check_hotelling():.6f}")

    print(f"\nPrice path:")
    for t in range(min(len(results), 8)):
        r = results.iloc[t]
        regime = "OIL" if r['regime'] > 0.5 else "SOLAR"
        print(f"  t={t}: p={r['p_energy']:.2f}, stock={r['stock']:.3f}, royalty={r['royalty']:.4f} [{regime}]")

    print("\nExhaustible resources test complete!")
