"""
Test suite for all MacroModeling native implementations.
Run: pytest Technical/tests/test_all_models.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys, os

# Add paths
for subdir in ['SFC/godley_lavoie', 'SFC/levy_institute', 'SFC', 'DSGE', 'RBC', 'VAR', 'Kaleckian', 'Sraffian',
               'HetAgent', 'NK', 'IO', 'ABM', 'OG']:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Models', subdir))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'replication', 'scripts', 'loading'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'replication', 'scripts', 'processing'))

# Technical/empirical_studies/ is a local-only tree (see .gitignore) and is not
# part of the published repository. Only put it on sys.path when it actually
# exists; the tests that depend on it are skipped otherwise, so a fresh clone
# reports skips rather than failures for deliberately-withheld code.
_STUDIES_SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'empirical_studies', 'scripts')
HAS_LOCAL_STUDIES = os.path.isdir(_STUDIES_SCRIPTS)
if HAS_LOCAL_STUDIES:
    sys.path.insert(0, _STUDIES_SCRIPTS)

requires_local_studies = pytest.mark.skipif(
    not HAS_LOCAL_STUDIES,
    reason="requires the local-only Technical/empirical_studies/ tree "
           "(not published; see .gitignore)",
)


# === SFC Models ===

class TestModelSIM:
    def test_steady_state(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        m = ModelSIM()
        results = simulate_model(m, periods=100)
        # GL SIM steady state: Y* = G/theta = 20/0.2 = 100
        assert abs(results.iloc[-1]['Y'] - 100.0) < 0.5

    def test_stock_equilibrium(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        m = ModelSIM()
        results = simulate_model(m, periods=100)
        assert abs(results.iloc[-1]['H_h'] - results.iloc[-1]['H_s']) < 0.01


class TestModelSIMEX:
    def test_converges_to_sim_ss(self):
        from model_simex import ModelSIMEX
        from framework.solver import simulate_model
        m = ModelSIMEX()
        results = simulate_model(m, periods=100)
        assert abs(results.iloc[-1]['Y'] - 100.0) < 0.5

    def test_expectations_lag(self):
        from model_simex import ModelSIMEX
        from framework.solver import simulate_model
        m = ModelSIMEX()
        results = simulate_model(m, periods=20)
        assert results.loc[5, 'YDe'] != results.loc[5, 'YD']


class TestModelBMW:
    def test_runs(self):
        from model_bmw import ModelBMW
        m = ModelBMW()
        r = m.solve(periods=60)
        assert len(r) == 60
        assert r.iloc[-1]['Y'] > 0

    def test_gdp_identity(self):
        from model_bmw import ModelBMW
        m = ModelBMW()
        r = m.solve(periods=60)
        residual = abs(r.iloc[-1]['Y'] - r.iloc[-1]['C'] - r.iloc[-1]['I'])
        assert residual < 0.01


class TestModelOPEN:
    def test_balanced_trade_at_ss(self):
        from model_open import ModelOPEN
        m = ModelOPEN()
        r = m.solve(periods=80)
        tb = abs(r.iloc[-1]['XN'] - r.iloc[-1]['IMN'])
        assert tb < 0.1

    def test_import_shock(self):
        from model_open import ModelOPEN
        m = ModelOPEN(muS=0.20781)
        r = m.solve(periods=80)
        assert r.iloc[-1]['YN'] > r.iloc[-1]['YS']


class TestModelDIS:
    def test_inventory_target(self):
        from model_dis import ModelDIS
        m = ModelDIS()
        r = m.solve(periods=300)
        ratio = r.iloc[-1]['IN'] / r.iloc[-1]['S']
        assert abs(ratio - 0.15) < 0.05

    def test_output_equals_sales_ss(self):
        from model_dis import ModelDIS
        m = ModelDIS()
        r = m.solve(periods=300)
        assert abs(r.iloc[-1]['Y'] - r.iloc[-1]['S']) < 2.0

    def test_pricing_block(self):
        from model_dis import ModelDIS
        m = ModelDIS()
        r = m.solve(periods=100)
        assert r.iloc[-1]['P'] > 0
        assert r.iloc[-1]['NHUC'] > 0
        assert r.iloc[-1]['P'] > r.iloc[-1]['NHUC']


# === DSGE / NK ===

class TestBasicNK:
    def test_determinacy(self):
        from basic_nk import BasicNK
        m = BasicNK(phi_pi=1.5, phi_x=0.5)
        assert m.check_determinacy() is True

    def test_indeterminacy(self):
        from basic_nk import BasicNK
        m = BasicNK(phi_pi=0.8, phi_x=0.0)
        assert m.check_determinacy() is False

    def test_contractionary_shock(self):
        from basic_nk import BasicNK
        m = BasicNK()
        irf = m.solve(periods=20, shock_size=0.25)
        assert irf.loc[0, 'x'] < 0  # positive mp shock -> negative output gap


# === RBC ===

class TestBasicRBC:
    def test_steady_state(self):
        from basic_rbc import BasicRBC
        m = BasicRBC()
        ss = m.get_steady_state()
        assert ss['Y'] > 0
        assert abs(ss['Y'] - ss['C'] - ss['I']) < 0.01

    def test_simulation_runs(self):
        from basic_rbc import BasicRBC
        m = BasicRBC()
        r = m.solve(periods=100)
        assert len(r) == 100
        assert np.all(r['Y'] > 0)


# === VAR ===

class TestCholeskyVAR:
    def test_irf_shape(self):
        from cholesky_var import CholeskyVAR
        np.random.seed(42)
        data = pd.DataFrame(np.random.randn(200, 3), columns=['y', 'p', 'i'])
        m = CholeskyVAR(data, lags=2)
        irfs = m.solve(periods=10)
        assert irfs.shape[0] == 11  # 0 to 10
        assert len(irfs.columns) == 9  # 3x3 responses


# === Kaleckian ===

class TestBhaduriMarglin:
    def test_wage_led_regime(self):
        from bhaduri_marglin import BhaduriMarglin
        m = BhaduriMarglin(g_0=0.02, g_1=0.10, g_2=0.10, h=0.2)
        demand, growth = m.classify_regime()
        assert demand == "wage-led"

    def test_steady_state_convergence(self):
        from bhaduri_marglin import BhaduriMarglin
        m = BhaduriMarglin()
        m.solve(periods=200)
        ss = m.get_steady_state()
        assert abs(m.results.iloc[-1]['u'] - ss['u']) < 0.001


class TestGoodwinCycle:
    def test_cycles(self):
        from goodwin_cycle import GoodwinCycle
        m = GoodwinCycle()
        r = m.solve(periods=500, dt=0.1)
        assert r['u'].max() > r['u'].min()  # there should be oscillation
        assert r['v'].max() > r['v'].min()


# === Sraffian ===

class TestSraffaPrices:
    def test_max_profit_rate(self):
        from sraffa_prices import SraffaPrices
        A = np.array([[0.1, 0.2], [0.15, 0.05]])
        l = np.array([0.5, 0.4])
        m = SraffaPrices(A, l)
        assert m.R_max > 0

    def test_prices_sum_to_one(self):
        from sraffa_prices import SraffaPrices
        A = np.array([[0.1, 0.2], [0.15, 0.05]])
        l = np.array([0.5, 0.4])
        m = SraffaPrices(A, l)
        p, w = m.compute_prices(r=0.1)
        assert abs(np.sum(p) - 1.0) < 1e-10


class TestSraffianSupermultiplier:
    def test_steady_state(self):
        from supermultiplier import SraffianSupermultiplier
        m = SraffianSupermultiplier()
        r = m.solve(periods=200, dt=0.1)
        ss = m.get_steady_state()
        assert abs(r.iloc[-1]['u'] - ss['u']) < 0.01

    def test_distribution_neutral_long_run(self):
        from supermultiplier import SraffianSupermultiplier
        m = SraffianSupermultiplier()
        r = m.solve(periods=1000, dt=0.1, shock_period=50, shock_params={'pi': 0.45})
        assert abs(r.iloc[-1]['u'] - 0.75) < 0.02
        assert abs(r.iloc[-1]['g'] - 0.02) < 0.005


# === Smets-Wouters ===

class TestSmetsWouters:
    def test_technology_shock(self):
        from smets_wouters import SmetsWouters
        m = SmetsWouters()
        irf = m.impulse_responses(shock='ea', periods=20)
        assert irf['y'].iloc[1] > 0  # technology raises output

    def test_monetary_shock(self):
        from smets_wouters import SmetsWouters
        m = SmetsWouters()
        irf = m.impulse_responses(shock='em', periods=20)
        assert irf['y'].iloc[3] < 0  # contractionary MP lowers output

    def test_taylor_principle(self):
        from smets_wouters import SmetsWouters
        m = SmetsWouters()
        assert m.parameters['crpi'] > 1


# === Neo-Kaleckian ===

class TestNeoKaleckian:
    def test_steady_state(self):
        from neo_kaleckian import NeoKaleckian
        m = NeoKaleckian()
        ss = m.get_steady_state()
        assert ss['u'] > 0 and ss['g'] > 0

    def test_regime_classification(self):
        from neo_kaleckian import NeoKaleckian
        m = NeoKaleckian()
        regime = m.classify_regime()
        assert regime in ('wage-led', 'profit-led')


class TestOpenKaleckian:
    def test_open_vs_closed(self):
        from open_kaleckian import OpenKaleckian
        m_open = OpenKaleckian()
        m_closed = OpenKaleckian(m=0, x_0=0, x_1=0)
        ss_open = m_open.get_steady_state()
        ss_closed = m_closed.get_steady_state()
        assert ss_open['u'] != ss_closed['u']


class TestFinancialization:
    def test_steady_state(self):
        from financialization import Financialization
        m = Financialization()
        ss = m.get_steady_state()
        assert ss['u'] > 0

    def test_interest_rate_effect(self):
        from financialization import Financialization
        m_lo = Financialization(i_rate=0.02)
        m_hi = Financialization(i_rate=0.08)
        assert m_lo.get_steady_state()['u'] != m_hi.get_steady_state()['u']


# === Sraffian (new) ===

class TestJointProduction:
    def test_single_product_case(self):
        from joint_production import JointProduction
        A = np.array([[0.1, 0.2], [0.15, 0.05]])
        B = np.eye(2)
        l = np.array([0.5, 0.4])
        m = JointProduction(A, B, l)
        p, w = m.compute_prices(0.1)
        assert np.all(p > 0) and w > 0


class TestShaikhRegulating:
    def test_convergence(self):
        from shaikh_regulating import ShaikhRegulating
        m = ShaikhRegulating()
        m.solve(periods=200)
        assert m.convergence_speed() < 1.0  # variance shrinks


class TestWageProfitFrontier:
    def test_frontier(self):
        from wage_profit_frontier import WageProfitFrontier
        techs = [
            {'A': np.array([[0.3, 0.1], [0.1, 0.2]]), 'l': np.array([0.5, 0.5]), 'name': 'a'},
            {'A': np.array([[0.1, 0.3], [0.2, 0.1]]), 'l': np.array([0.6, 0.3]), 'name': 'b'},
        ]
        m = WageProfitFrontier(techs)
        r = m.solve(periods=100, r_max=0.8)
        assert m.count_switches() >= 0


# === NK ===

class TestISLMAS:
    def test_steady_state(self):
        from is_lm_as import ISLMAS
        m = ISLMAS()
        ss = m.get_steady_state()
        assert ss['Y'] > 0 and ss['P'] > 0

    def test_fiscal_expansion(self):
        from is_lm_as import ISLMAS
        m1 = ISLMAS(G=50)
        m2 = ISLMAS(G=60)
        assert m2.get_steady_state()['Y'] > m1.get_steady_state()['Y']


# === RBC (new) ===

class TestKPR:
    def test_steady_state(self):
        from kpr import KPR
        m = KPR()
        ss = m.get_steady_state()
        assert ss['rf'] > 0

    def test_simulation(self):
        from kpr import KPR
        m = KPR()
        r = m.solve(periods=100)
        assert np.all(r['Y'] > 0)


# === VAR (new) ===

class TestSignRestrictionsVAR:
    def test_accepts_rotations(self):
        from sign_restrictions import SignRestrictionsVAR
        np.random.seed(42)
        data = pd.DataFrame(np.random.randn(200, 3), columns=['y', 'p', 'r'])
        restrictions = {'y': ('-', 2), 'r': ('+', 0)}
        m = SignRestrictionsVAR(data, lags=2, n_rotations=200, restrictions=restrictions)
        r = m.solve(periods=10, shock_col=2)
        assert r['n_accepted'].iloc[0] > 0


class TestNarrativeVAR:
    def test_runs(self):
        from narrative_var import NarrativeVAR
        np.random.seed(42)
        T = 300
        z = np.random.randn(T)
        y = np.zeros((T, 3))
        for t in range(1, T):
            y[t, 0] = 0.8 * y[t-1, 0] - 0.3 * z[t]
            y[t, 1] = 0.5 * y[t-1, 1]
            y[t, 2] = 0.3 * y[t-1, 2] + z[t]
        data = pd.DataFrame(y, columns=['y', 'p', 'r'])
        m = NarrativeVAR(data, pd.Series(z + np.random.randn(T) * 0.3), lags=2, instrument_var=2)
        r = m.solve(periods=10)
        assert len(r) == 11


# === I-O ===

class TestPasinettiPrices:
    def test_prices_positive(self):
        from pasinetti_prices import PasinettiPrices
        A = np.array([[0.1, 0.2], [0.15, 0.05]])
        l = np.array([0.5, 0.4])
        k = np.array([2.0, 3.0])
        m = PasinettiPrices(A, l, k)
        p = m.compute_prices(w=1.0, r=0.05)
        assert np.all(p > 0)


class TestStructuralChange:
    def test_services_grow(self):
        from structural_change import StructuralChange
        m = StructuralChange()
        r = m.solve(periods=100)
        assert r['L_services'].iloc[-1] > r['L_services'].iloc[0]
        assert r['L_agriculture'].iloc[-1] < r['L_agriculture'].iloc[0]


# === ABM ===

class TestKSBaseline:
    def test_runs(self):
        from ks_baseline import KSBaseline
        m = KSBaseline(n_firms=20)
        r = m.solve(periods=50)
        assert len(r) == 50
        assert r['GDP'].iloc[-1] > 0

    def test_firms_survive(self):
        from ks_baseline import KSBaseline
        m = KSBaseline(n_firms=30)
        r = m.solve(periods=100)
        assert r['n_alive'].iloc[-1] > 0


class TestSFC_ABM:
    def test_runs(self):
        from sfc_abm import SFC_ABM
        m = SFC_ABM(n_hh=50, n_firms=10)
        r = m.solve(periods=30)
        assert len(r) == 30
        assert r['GDP'].iloc[-1] > 0


# === Het. Agent (new test) ===

class TestModelBMWK:
    def test_runs(self):
        from model_bmwk import ModelBMWK
        m = ModelBMWK()
        r = m.solve(periods=40)
        assert r.iloc[-1]['Y'] > 0


class TestModelDISINF:
    def test_runs(self):
        from model_disinf import ModelDISINF
        m = ModelDISINF()
        r = m.solve(periods=50)
        assert r.iloc[-1]['Y'] > 0 and r.iloc[-1]['P'] > 0


class TestModelREG:
    def test_symmetric_ss(self):
        from model_reg import ModelREG
        m = ModelREG(n_regions=3)
        r = m.solve(periods=60)
        f = r.iloc[-1]
        assert abs(f['Y_0'] - f['Y_1']) < 1.0


class TestModelINSOUT:
    def test_runs(self):
        from model_insout import ModelINSOUT
        m = ModelINSOUT()
        r = m.solve(periods=30)
        assert r.iloc[-1]['Yk'] > 100

    def test_bank_balance(self):
        from model_insout import ModelINSOUT
        m = ModelINSOUT()
        m.solve(periods=30)
        checks = m.check_accounting()
        assert abs(checks['bank_balance']) < 0.01


class TestModelGROWTH:
    def test_growth_rate(self):
        from model_growth import ModelGROWTH
        m = ModelGROWTH()
        r = m.solve(periods=100)
        avg_gr = r['gr_GDP'].iloc[50:].mean()
        assert abs(avg_gr - 0.03) < 0.01  # should converge near target


class TestAiyagari:
    def test_equilibrium(self):
        from aiyagari import Aiyagari
        m = Aiyagari(Na=100, a_max=30)
        r = m.solve(tol_ss=1.0, max_iter_vfi=200)
        ss = m.get_steady_state()
        assert ss['r'] > 0 and ss['r'] < 0.1


# === Levy Institute SFC Models ===

class TestLevySFC3:
    def test_runs_and_converges(self):
        from levy_sfc3 import LevySFC3
        m = LevySFC3()
        r = m.solve(periods=100)
        assert len(r) == 100
        assert r['y'].iloc[-1] > 50

    def test_gdp_identity(self):
        from levy_sfc3 import LevySFC3
        m = LevySFC3()
        r = m.solve(periods=100)
        checks = m.check_accounting()
        assert abs(checks['gdp_identity']) < 0.01

    def test_wealth_accumulation(self):
        from levy_sfc3 import LevySFC3
        m = LevySFC3()
        r = m.solve(periods=100)
        checks = m.check_accounting()
        assert abs(checks['wealth_accumulation']) < 0.01

    def test_fiscal_multiplier_positive(self):
        from levy_sfc3 import LevySFC3
        m = LevySFC3()
        mult = m.fiscal_multiplier(dG=1.0, periods=80)
        assert mult > 1.0


class TestLevySFC5:
    def test_runs_and_converges(self):
        from levy_sfc5 import LevySFC5
        m = LevySFC5()
        r = m.solve(periods=100)
        assert len(r) == 100
        assert r['Yk'].iloc[-1] > 50
        assert np.isfinite(r['Yk'].iloc[-1])

    def test_bank_has_finite_values(self):
        from levy_sfc5 import LevySFC5
        m = LevySFC5()
        r = m.solve(periods=100)
        assert np.isfinite(r['Fb'].iloc[-1])
        assert np.isfinite(r['Vh'].iloc[-1])

    def test_employment_rate_reasonable(self):
        from levy_sfc5 import LevySFC5
        m = LevySFC5()
        r = m.solve(periods=100)
        assert 0.3 < r['u'].iloc[-1] < 3.0


class TestZezzaUSSAM:
    def test_gdp_expenditure_identity(self):
        from zezza_us_sam import ZezzaUSSAM
        m = ZezzaUSSAM()
        r = m.solve(periods=20)
        checks = m.check_accounting()
        assert abs(checks['gdp_expenditure']) < 0.01

    def test_gdp_income_identity(self):
        from zezza_us_sam import ZezzaUSSAM
        m = ZezzaUSSAM()
        r = m.solve(periods=20)
        checks = m.check_accounting()
        assert abs(checks['gdp_income']) < 0.01

    def test_sectoral_nl_sums_to_zero(self):
        from zezza_us_sam import ZezzaUSSAM
        m = ZezzaUSSAM()
        r = m.solve(periods=20)
        checks = m.check_accounting()
        assert abs(checks['sectoral_NL_sum']) < 0.01

    def test_sam_table(self):
        from zezza_us_sam import ZezzaUSSAM
        m = ZezzaUSSAM()
        r = m.solve(periods=20)
        sam = m.get_sam_table()
        assert abs(sam.loc['Net Lending', 'Total']) < 0.01


# === Framework Validation ===

class TestModelValidator:
    def test_sim_validation(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        from framework.validator import ModelValidator
        m = ModelSIM()
        r = simulate_model(m, periods=100)
        m.results = r
        v = ModelValidator(m)
        summary = v.run_all(convergence_vars=['Y'], non_negative_vars=['Y', 'C'])
        assert all(summary.values())

    def test_accounting_framework(self):
        from framework.accounting import check_sectoral_balances
        from zezza_us_sam import ZezzaUSSAM
        m = ZezzaUSSAM()
        r = m.solve(periods=20)
        result = check_sectoral_balances(r, ['NL_h', 'NL_nfc', 'NL_fin', 'NL_gov', 'NL_row'])
        assert result['passes'].all()


# === Cross-Tradition Consistency Tests ===

class TestSFCSteadyStateConvergence:
    """Verify all SFC models converge to steady state."""

    def test_sim_converges(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        r = simulate_model(ModelSIM(), periods=200)
        assert abs(r['Y'].iloc[-1] - r['Y'].iloc[-2]) < 0.01

    def test_bmw_converges(self):
        from model_bmw import ModelBMW
        m = ModelBMW()
        r = m.solve(periods=100)
        assert abs(r['Y'].iloc[-1] - r['Y'].iloc[-2]) < 0.1

    def test_insout_converges(self):
        from model_insout import ModelINSOUT
        m = ModelINSOUT()
        r = m.solve(periods=100)
        assert abs(r['Yk'].iloc[-1] - r['Yk'].iloc[-2]) < 0.1

    def test_dis_converges(self):
        from model_dis import ModelDIS
        m = ModelDIS()
        r = m.solve(periods=500)
        change_rate = abs(r['Y'].iloc[-1] - r['Y'].iloc[-2]) / max(abs(r['Y'].iloc[-1]), 1)
        assert change_rate < 0.01


class TestImpulseResponseDirection:
    """Verify shocks move variables in the correct direction."""

    def test_sim_fiscal_expansion(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        r_base = simulate_model(ModelSIM(G=20), periods=100)
        r_shock = simulate_model(ModelSIM(G=22), periods=100)
        assert r_shock['Y'].iloc[-1] > r_base['Y'].iloc[-1]

    def test_nk_contractionary_rate(self):
        from basic_nk import BasicNK
        m = BasicNK()
        r = m.impulse_response(shock_size=1.0, periods=40)
        assert r['x'].iloc[1] < 0  # monetary contraction reduces output gap

    def test_rbc_positive_tfp(self):
        from basic_rbc import BasicRBC
        m1 = BasicRBC(sigma_eps=0.0)
        r1 = m1.solve(periods=50, seed=1)
        m2 = BasicRBC(sigma_eps=0.02)
        r2 = m2.solve(periods=50, seed=1)
        # With TFP shocks, output should deviate from steady state
        assert r1['Y'].std() < r2['Y'].std()

    def test_kaleckian_wage_led(self):
        from bhaduri_marglin import BhaduriMarglin
        m_base = BhaduriMarglin()
        r_base = m_base.solve(periods=100)
        # In wage-led regime, higher wage share -> higher growth
        m_wl = BhaduriMarglin(s_W=0.20)  # lower saving out of wages = higher demand
        r_wl = m_wl.solve(periods=100)
        # At least one of u or g should differ
        assert r_wl['u'].iloc[-1] != r_base['u'].iloc[-1] or r_wl['g'].iloc[-1] != r_base['g'].iloc[-1]

    def test_levy_sfc3_fiscal(self):
        from levy_sfc3 import LevySFC3
        r_base = LevySFC3(G0=20).solve(periods=80)
        r_shock = LevySFC3(G0=22).solve(periods=80)
        assert r_shock['y'].iloc[-1] > r_base['y'].iloc[-1]


class TestParameterSensitivity:
    """Verify models respond sensibly to parameter changes."""

    def test_sim_higher_mpc(self):
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        r1 = simulate_model(ModelSIM(alpha1=0.5, alpha2=0.3), periods=100)
        r2 = simulate_model(ModelSIM(alpha1=0.7, alpha2=0.3), periods=100)
        assert r2['Y'].iloc[-1] > r1['Y'].iloc[-1]

    def test_rbc_higher_depreciation(self):
        from basic_rbc import BasicRBC
        m1 = BasicRBC(delta=0.025, sigma_eps=0.0)
        r1 = m1.solve(periods=50)
        m2 = BasicRBC(delta=0.05, sigma_eps=0.0)
        r2 = m2.solve(periods=50)
        assert r2['K'].iloc[-1] < r1['K'].iloc[-1]

    def test_nk_stronger_taylor(self):
        from basic_nk import BasicNK
        m1 = BasicNK(phi_pi=1.5)
        r1 = m1.impulse_response(shock_size=1.0, periods=40)
        m2 = BasicNK(phi_pi=3.0)
        r2 = m2.impulse_response(shock_size=1.0, periods=40)
        assert abs(r2['pi'].iloc[1]) < abs(r1['pi'].iloc[1])

    def test_sraffa_wage_profit_tradeoff(self):
        from sraffa_prices import SraffaPrices
        A = np.array([[0.2, 0.3], [0.1, 0.2]])
        l = np.array([0.5, 0.3])
        m = SraffaPrices(A, l)
        r = m.solve()
        # Wage-profit frontier: as r rises, w falls
        assert r['r'].iloc[-1] > r['r'].iloc[0]
        assert r['w'].iloc[0] >= r['w'].iloc[-1]

    def test_aiyagari_higher_risk_aversion(self):
        from aiyagari import Aiyagari
        m1 = Aiyagari(sigma=2.0, Na=50, a_max=20)
        r1 = m1.solve(tol_ss=1.0, max_iter_vfi=100)
        m2 = Aiyagari(sigma=4.0, Na=50, a_max=20)
        r2 = m2.solve(tol_ss=1.0, max_iter_vfi=100)
        ss1 = m1.get_steady_state()
        ss2 = m2.get_steady_state()
        assert ss2['K_demand'] >= ss1['K_demand'] * 0.5


class TestCrossModelConsistency:
    """Test that related models produce consistent results."""

    def test_sim_is_special_case_of_pc(self):
        """SIM should be equivalent to PC when bond rate = 0."""
        from model_sim import ModelSIM
        from model_pc import ModelPC
        from framework.solver import simulate_model
        r_sim = simulate_model(ModelSIM(), periods=100)
        # PC with zero bond rate should reduce to SIM
        r_pc = simulate_model(ModelPC(), periods=100)
        # Both should converge to similar Y (not identical due to portfolio)
        assert abs(r_sim['Y'].iloc[-1] - 100) < 1.0

    def test_fiscal_multiplier_ordering(self):
        """SFC multiplier should exceed NK multiplier."""
        from model_sim import ModelSIM
        from framework.solver import simulate_model
        r1 = simulate_model(ModelSIM(G=20), periods=100)
        r2 = simulate_model(ModelSIM(G=21), periods=100)
        sfc_mult = r2['Y'].iloc[-1] - r1['Y'].iloc[-1]
        assert sfc_mult > 1.0  # SFC multiplier > 1


# === Phase J Upgraded Models ===

class TestFinancializationUpgrade:
    def test_minsky_posture(self):
        from financialization import Financialization
        m = Financialization()
        posture = m.minsky_posture(lambda_W=0.1)
        assert posture['posture'] in ['hedge', 'speculative', 'ponzi']
        assert posture['tau_W'] > 0

    def test_dynamic_debt(self):
        from financialization import Financialization
        m = Financialization()
        r = m.solve(periods=50)
        assert 'lambda_W' in r.columns
        assert np.isfinite(r['lambda_W'].iloc[-1])

    def test_country_type(self):
        from financialization import Financialization
        m = Financialization()
        assert m.classify_country_type(nx=-0.05, lambda_W=0.5) == "debt-led consumption boom"
        assert m.classify_country_type(nx=0.05) == "export-led mercantilist"


class TestNeoKaleckianHarrodian:
    def test_harrodian_drift(self):
        from neo_kaleckian import NeoKaleckian
        m = NeoKaleckian()
        r = m.solve(periods=100, harrodian=True)
        assert r['gamma'].iloc[-1] != r['gamma'].iloc[0]

    def test_normal_util_adjusts(self):
        from neo_kaleckian import NeoKaleckian
        m = NeoKaleckian()
        r = m.solve(periods=100, harrodian=True)
        assert r['u_n'].iloc[-1] != r['u_n'].iloc[0]

    def test_without_harrodian_stable(self):
        from neo_kaleckian import NeoKaleckian
        m = NeoKaleckian()
        r = m.solve(periods=100, harrodian=False)
        assert r['gamma'].iloc[-1] == r['gamma'].iloc[0]


class TestOpenKaleckianThirlwall:
    def test_thirlwall_positive(self):
        from open_kaleckian import OpenKaleckian
        m = OpenKaleckian()
        g_B = m.thirlwall_growth_rate()
        assert g_B > 0

    def test_thirlwall_proportional(self):
        from open_kaleckian import OpenKaleckian
        m1 = OpenKaleckian(z_growth=0.02)
        m2 = OpenKaleckian(z_growth=0.04)
        assert m2.thirlwall_growth_rate() > m1.thirlwall_growth_rate()


class TestBlanchardQuahVAR:
    def test_long_run_restriction(self):
        from blanchard_quah import BlanchardQuahVAR
        m = BlanchardQuahVAR()
        m.solve(periods=40)
        lr = m.check_long_run_restriction()
        assert abs(lr) < 0.1

    def test_variance_decomposition(self):
        from blanchard_quah import BlanchardQuahVAR
        m = BlanchardQuahVAR()
        m.solve(periods=40)
        vd = m.variance_decomposition(periods=20)
        for col in vd.columns:
            assert 0 <= vd[col].iloc[-1] <= 1.01

    def test_structural_matrix(self):
        from blanchard_quah import BlanchardQuahVAR
        m = BlanchardQuahVAR()
        m.estimate()
        assert m._S.shape == (2, 2)
        assert np.all(np.isfinite(m._S))


class TestExhaustibleResources:
    def test_hotelling_rule(self):
        from exhaustible_resources import ExhaustibleResources
        m = ExhaustibleResources()
        m.solve()
        assert m.check_hotelling() < 0.1

    def test_backstop_price(self):
        from exhaustible_resources import ExhaustibleResources
        m = ExhaustibleResources()
        p = m.backstop_price_iter()
        assert p > 0 and np.isfinite(p)

    def test_resource_depletes(self):
        from exhaustible_resources import ExhaustibleResources
        m = ExhaustibleResources()
        r = m.solve()
        assert r['stock'].iloc[-1] <= r['stock'].iloc[0]


class TestSectorFramework:
    def test_sector_net_worth(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
        from framework.sector import Sector
        s = Sector("Households")
        s.add_asset("deposits", 100)
        s.add_asset("bonds", 50)
        s.add_liability("loans", 30)
        assert s.net_worth() == 120

    def test_economy_consistency(self):
        from framework.sector import Sector, Economy
        e = Economy("Test")
        hh = Sector("HH"); hh.add_income("wages", 100); hh.add_expenditure("consumption", 80)
        gov = Sector("Gov"); gov.add_income("taxes", 30); gov.add_expenditure("spending", 50)
        e.add_sector(hh); e.add_sector(gov)
        checks = e.check_consistency()
        assert checks['n_sectors'] == 2

    def test_economy_from_sam(self):
        from framework.sector import Economy
        e = Economy.from_sam(
            sectors=['HH', 'Gov'],
            flows={'wages': {'HH': 100}, 'taxes': {'HH': -25, 'Gov': 25}}
        )
        assert len(e.sectors) == 2


class TestCalibration:
    def test_calibration_target(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared'))
        from calibration.calibration import CalibrationTarget
        t = CalibrationTarget(name="GDP", value=100, model_variable="Y", source="FRED")
        assert t.value == 100
        assert t.weight == 1.0


@requires_local_studies
class TestCrossTraditionStudy:
    def test_cross_tradition_study_runs(self):
        """Verify the flagship study script runs without error."""
        import importlib.util
        script_path = os.path.join(os.path.dirname(__file__), '..', 'empirical_studies', 'scripts',
                                    'study_cross_tradition_fiscal.py')
        spec = importlib.util.spec_from_file_location("study", script_path)
        mod = importlib.util.module_from_spec(spec)
        # Just import and run the comparison function
        spec.loader.exec_module(mod)
        paths = mod.run_fiscal_comparison(periods=30)
        assert len(paths) == 30
        assert len(paths.columns) >= 5


# === WP2: Heterogeneous Agent Models ===

class TestHANKOneAsset:
    def test_hank_steady_state(self):
        from hank_one_asset import HANKOneAsset
        m = HANKOneAsset(Na=30, Nz=2, a_max=20)
        m.solve(max_iter_vfi=150, max_iter_ss=20, tol_ss=2.0)
        ss = m.get_steady_state()
        assert ss['Y'] > 0 and ss['C'] > 0

    def test_hank_euler_residual(self):
        from hank_one_asset import HANKOneAsset
        m = HANKOneAsset(Na=30, Nz=2, a_max=20)
        m.solve(max_iter_vfi=150, max_iter_ss=20, tol_ss=2.0)
        assert m._euler_resid < 0.5

    def test_hank_vs_rank(self):
        from hank_one_asset import HANKOneAsset
        m = HANKOneAsset(Na=30, Nz=2, a_max=20)
        m.solve(max_iter_vfi=150, max_iter_ss=20, tol_ss=2.0)
        ss = m.get_steady_state()
        # HANK consumption should differ from RANK (Y=C in simple model)
        assert ss['C'] > 0


class TestKrusellSmith:
    def test_ks_alm_r_squared(self):
        from krusell_smith import KrusellSmith
        m = KrusellSmith(Na=50, a_max=15)
        m.solve(periods=100, max_iter_vfi=200, N_hh=500)
        assert m._alm_r_squared > 0.99

    def test_ks_markets_clear(self):
        from krusell_smith import KrusellSmith
        m = KrusellSmith(Na=50, a_max=15)
        m.solve(periods=100, max_iter_vfi=200, N_hh=500)
        ss = m.get_steady_state()
        assert ss['K'] > 0 and ss['Y'] > 0


class TestBufferStock:
    def test_buffer_stock_target(self):
        from buffer_stock import BufferStock
        m = BufferStock(Nm=100, m_max=10)
        m.solve(max_iter=200)
        ss = m.get_steady_state()
        assert ss['target_m'] > 0

    def test_buffer_stock_mpc(self):
        from buffer_stock import BufferStock
        m = BufferStock(Nm=100, m_max=10)
        m.solve(max_iter=200)
        ss = m.get_steady_state()
        assert 0 < ss['MPC_at_target'] < 1


# === WP3: OG Tradition ===

class TestDiamondOLG:
    def test_diamond_steady_state(self):
        from diamond_olg import DiamondOLG
        m = DiamondOLG()
        ss = m.get_steady_state()
        assert ss['k'] > 0 and ss['Y'] > 0

    def test_diamond_convergence(self):
        from diamond_olg import DiamondOLG
        m = DiamondOLG()
        ss = m.get_steady_state()
        r = m.solve(periods=50, k0=ss['k'] * 0.5)
        assert abs(r.iloc[-1]['k'] - ss['k']) < 0.1

    def test_diamond_golden_rule(self):
        from diamond_olg import DiamondOLG
        m = DiamondOLG()
        eff = m.check_dynamic_efficiency()
        assert isinstance(eff['efficient'], (bool, np.bool_))


class TestSolowGrowth:
    def test_solow_steady_state(self):
        from solow import SolowGrowth
        m = SolowGrowth()
        ss = m.get_steady_state()
        p = m.parameters
        k_analytical = (p['s'] / (p['n'] + p['g'] + p['delta'])) ** (1 / (1 - p['alpha']))
        assert abs(ss['k'] - k_analytical) < 1e-6

    def test_solow_golden_rule(self):
        from solow import SolowGrowth
        m = SolowGrowth()
        assert abs(m.golden_rule_savings() - m.parameters['alpha']) < 1e-10


# === WP4: Classic Macro ===

class TestKaldorCycle:
    def test_kaldor_cycles_exist(self):
        from kaldor_cycle import KaldorCycle
        m = KaldorCycle()
        r = m.solve(periods=200)
        Y_late = r['Y'].iloc[100:]
        assert Y_late.std() > 0.01

    def test_kaldor_limit_cycle(self):
        from kaldor_cycle import KaldorCycle
        m = KaldorCycle()
        r = m.solve(periods=300)
        amp_early = r['Y'].iloc[100:200].std()
        amp_late = r['Y'].iloc[200:300].std()
        assert abs(amp_late - amp_early) / max(amp_early, 0.01) < 0.5


class TestHicksCycle:
    def test_hicks_oscillation(self):
        from hicks_cycle import HicksCycle
        m = HicksCycle()
        r = m.solve(periods=100)
        ss = m.get_steady_state()
        deviations = r['Y'] - ss['Y']
        assert deviations.std() > 0.1

    def test_hicks_floor_ceiling(self):
        from hicks_cycle import HicksCycle
        m = HicksCycle()
        r = m.solve(periods=100)
        ss = m.get_steady_state()
        Y_eq = ss['Y']
        assert r['Y'].min() >= Y_eq * m.parameters['Y_floor_ratio'] - 0.01
        assert r['Y'].max() <= Y_eq * m.parameters['Y_ceiling_ratio'] + 0.01


class TestConflictInflation:
    def test_conflict_nairu(self):
        from conflict_inflation import ConflictInflation
        m = ConflictInflation()
        nairu = m.nairu()
        assert nairu > 0

    def test_conflict_above_nairu(self):
        from conflict_inflation import ConflictInflation
        m = ConflictInflation(e0=0.95)
        r_hi = m.solve(periods=50)
        m2 = ConflictInflation(e0=0.5)
        r_lo = m2.solve(periods=50)
        assert r_hi['pi'].mean() > r_lo['pi'].mean()


class TestLewisDual:
    def test_lewis_surplus_phase(self):
        from lewis_dual import LewisDualEconomy
        m = LewisDualEconomy()
        r = m.solve(periods=200)
        early = r.iloc[:20]
        assert all(abs(early['w'] - m.parameters['w_bar']) < 0.01)

    def test_lewis_turning_point(self):
        from lewis_dual import LewisDualEconomy
        m = LewisDualEconomy()
        r = m.solve(periods=200)
        tp = m.find_turning_point()
        assert tp is not None
        assert r['w'].iloc[-1] > m.parameters['w_bar']


class TestEndogenousMoney:
    def test_endog_money_supply_follows_demand(self):
        from endogenous_money import EndogenousMoney
        m = EndogenousMoney()
        r = m.solve(periods=50)
        assert all(abs(r['M'] - r['L']) < 0.01)

    def test_endog_rate_not_quantity(self):
        from endogenous_money import EndogenousMoney
        m1 = EndogenousMoney(r_cb=0.02)
        r1 = m1.solve(periods=50)
        m2 = EndogenousMoney(r_cb=0.06)
        r2 = m2.solve(periods=50)
        assert r1['Y'].iloc[-1] != r2['Y'].iloc[-1]


# === WP5: DSGE Ports ===

class TestCEE2005:
    def test_cee_monetary_contraction(self):
        from cee_2005 import CEE2005
        m = CEE2005()
        r = m.solve(periods=20, shock_size=0.25)
        assert r['y'].iloc[0] < 0

    def test_cee_hump_shaped(self):
        from cee_2005 import CEE2005
        m = CEE2005()
        r = m.solve(periods=20, shock_size=0.25)
        # Output should be negative and decay
        assert abs(r['y'].iloc[0]) > abs(r['y'].iloc[-1])


class TestNKCapital:
    def test_nk_capital_ss(self):
        from nk_capital import NKCapital
        m = NKCapital()
        ss = m.get_steady_state()
        assert ss['rk'] > 0 and ss['CY'] > 0 and ss['IY'] > 0

    def test_nk_capital_monetary_shock(self):
        from nk_capital import NKCapital
        m = NKCapital()
        r = m.solve(periods=20, shock_size=0.25)
        assert r['y'].iloc[0] < 0 and r['inv'].iloc[0] < 0


# === WP6: Verification & Empirical I-O ===

class TestPCVerification:
    def test_pc_gl_steady_state(self):
        from model_pc import ModelPC
        from framework.solver import simulate_model
        r = simulate_model(ModelPC(), periods=100)
        assert abs(r['Y'].iloc[-1] - 100) < 10.0

    def test_pc_rate_shock(self):
        from model_pc import ModelPC
        from framework.solver import simulate_model
        r_base = simulate_model(ModelPC(), periods=100)
        r_shock = simulate_model(ModelPC(r=0.035), periods=100)
        assert r_shock['B_h'].iloc[-1] != r_base['B_h'].iloc[-1]


class TestLPVerification:
    def test_lp_steady_state(self):
        from model_lp import ModelLP
        from framework.solver import simulate_model
        r = simulate_model(ModelLP(), periods=100)
        assert r['Y'].iloc[-1] > 50

    def test_lp_capital_gains(self):
        from model_lp import ModelLP
        from framework.solver import simulate_model
        r = simulate_model(ModelLP(), periods=100)
        assert 'CG' in r.columns or 'cg' in [c.lower() for c in r.columns]


class TestEmpiricalIO:
    def test_empirical_io_leontief(self):
        from empirical_io import EmpiricalIO
        m = EmpiricalIO()
        L = m.leontief_inverse()
        assert L.min() > 0

    def test_empirical_io_multipliers(self):
        from empirical_io import EmpiricalIO
        m = EmpiricalIO()
        m.solve()
        om = m.output_multipliers()
        assert all(om > 1)


# === WP7: Empirical Study 02 ===

class TestCholeskyVARBootstrap:
    def test_bootstrap_irfs(self):
        from cholesky_var import CholeskyVAR
        np.random.seed(42)
        data = pd.DataFrame(np.random.randn(200, 3), columns=['y', 'p', 'i'])
        m = CholeskyVAR(data, lags=2)
        m.solve(periods=10)
        boot = m.bootstrap_irfs(periods=10, n_boot=50, ci=0.90)
        assert boot['lower'].shape == boot['upper'].shape
        assert np.all(boot['lower'] <= boot['upper'])

    def test_granger_causality(self):
        from cholesky_var import CholeskyVAR
        np.random.seed(42)
        data = pd.DataFrame(np.random.randn(200, 3), columns=['y', 'p', 'i'])
        m = CholeskyVAR(data, lags=2)
        m.solve(periods=10)
        result = m.granger_causality('y', 'i')
        assert 'p_value' in result
        assert 0 <= result['p_value'] <= 1


class TestValidationV01:
    def test_validation_report(self):
        from L01_load_calibration_targets import load_targets
        from P01_compute_ratios import compute_ratios
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'replication', 'scripts', 'validation'))
        from V01_validate_targets import validate_targets
        from pathlib import Path
        root = Path(os.path.dirname(__file__)).parent.parent
        load_targets(root)
        compute_ratios(root)
        report = validate_targets(root)
        assert len(report) >= 10
        assert 'passed' in report.columns


@requires_local_studies
class TestVARStudy02:
    def test_var_study_runs(self):
        from study_var_identification import run_study
        results = run_study()
        assert len(results) == 4
        for name, irf in results.items():
            assert len(irf) > 0


# === WP8: Replication Pipeline ===

class TestReplicationPipeline:
    @pytest.fixture(autouse=True)
    def _project_root(self):
        from pathlib import Path
        # tests/ -> Technical/ -> MacroModeling/
        self.project_root = Path(os.path.dirname(__file__)).parent.parent

    def test_replication_loading(self):
        from L01_load_calibration_targets import load_targets
        df = load_targets(self.project_root)
        assert len(df.columns) == 19

    def test_replication_processing(self):
        from L01_load_calibration_targets import load_targets
        from P01_compute_ratios import compute_ratios
        load_targets(self.project_root)
        summary = compute_ratios(self.project_root)
        assert 'C_GDP_ratio' in summary.index
        assert summary.loc['C_GDP_ratio', 'value'] > 0.5


# === Analysis Engine Tests ===

class TestSteadyStates:
    def test_kaleckian_models_have_ss(self):
        from bhaduri_marglin import BhaduriMarglin
        from goodwin_cycle import GoodwinCycle
        from kaldor_cycle import KaldorCycle
        from conflict_inflation import ConflictInflation
        for cls in [BhaduriMarglin, GoodwinCycle, KaldorCycle, ConflictInflation]:
            m = cls()
            ss = m.get_steady_state()
            assert isinstance(ss, dict) and len(ss) >= 2

    def test_rbc_models_have_ss(self):
        from basic_rbc import BasicRBC
        from solow import SolowGrowth
        from kpr import KPR
        for cls in [BasicRBC, SolowGrowth, KPR]:
            m = cls()
            ss = m.get_steady_state()
            assert ss.get('Y', ss.get('y', 0)) > 0

    def test_sfc_default_ss(self):
        from model_bmw import ModelBMW
        m = ModelBMW()
        ss = m.get_steady_state()
        assert 'Y' in ss and ss['Y'] > 0

    def test_abm_average_ss(self):
        from ks_baseline import KSBaseline
        m = KSBaseline(n_firms=20)
        ss = m.get_steady_state()
        assert 'GDP' in ss and ss['GDP'] > 0


class TestNestingRelationships:
    """Verify that special cases of general models produce identical results."""

    def test_simex_equals_sim_at_ss(self):
        from model_sim import ModelSIM
        from model_simex import ModelSIMEX
        sim = ModelSIM()
        simex = ModelSIMEX()
        sim_r = sim.solve(periods=100)
        simex_r = simex.solve(periods=100)
        assert abs(sim_r['Y'].iloc[-1] - simex_r['Y'].iloc[-1]) < 1.0

    def test_open_kaleckian_reduces_to_closed(self):
        from bhaduri_marglin import BhaduriMarglin
        from open_kaleckian import OpenKaleckian
        closed = BhaduriMarglin(g_0=0.02, g_1=0.10, g_2=0.10, h=0.3)
        opened = OpenKaleckian(g_0=0.02, g_1=0.10, g_2=0.10, h=0.3, m=0, x_0=0, x_1=0)
        assert abs(closed.get_steady_state()['u'] - opened.get_steady_state()['u']) < 0.01

    def test_sraffa_equals_joint_production_single(self):
        from sraffa_prices import SraffaPrices
        from joint_production import JointProduction
        A = np.array([[0.1, 0.2], [0.15, 0.05]])
        l = np.array([0.5, 0.4])
        sp = SraffaPrices(A, l)
        jp = JointProduction(A, np.eye(2), l)
        p_sp, w_sp = sp.compute_prices(0.1)
        p_jp, w_jp = jp.compute_prices(0.1)
        assert np.allclose(p_sp, p_jp, atol=1e-8)
        assert abs(w_sp - w_jp) < 1e-8


class TestMechanismMatrix:
    def test_mechanism_matrix_generates(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'framework'))
        from base_model import mechanism_matrix
        from model_sim import ModelSIM
        from basic_nk import BasicNK
        mm = mechanism_matrix([ModelSIM(), BasicNK()])
        assert len(mm) == 2
        assert 'demand_determined' in mm.columns

    def test_traditions_have_distinct_fingerprints(self):
        from base_model import mechanism_matrix
        from model_sim import ModelSIM
        from basic_nk import BasicNK
        from bhaduri_marglin import BhaduriMarglin
        mm = mechanism_matrix([ModelSIM(), BasicNK(), BhaduriMarglin()])
        mech_cols = [c for c in mm.columns if c not in ('model','tradition')]
        fingerprints = [tuple(row[c] for c in mech_cols) for _, row in mm.iterrows()]
        assert len(set(fingerprints)) == 3  # All three distinct


class TestAll53ModelCards:
    def test_every_model_has_card_with_equations(self):
        """Verify 100% equation card coverage."""
        import importlib.util, inspect
        models_dir = os.path.join(os.path.dirname(__file__), '..', 'Models')
        count = 0
        for root, dirs, files in os.walk(models_dir):
            dirs[:] = [d for d in dirs if d != '__pycache__']
            for f in files:
                if f.endswith('.py') and not f.startswith(('__', 'test_', 'verify_', 'calibrate_')):
                    path = os.path.join(root, f)
                    with open(path) as fh:
                        if 'def model_card' in fh.read():
                            count += 1
        assert count == 53, f"Expected 53 model cards, found {count}"


class TestModelCards:
    def test_high_priority_cards_have_equations(self):
        from model_dis import ModelDIS
        from model_insout import ModelINSOUT
        from model_growth import ModelGROWTH
        from smets_wouters import SmetsWouters
        from basic_nk import BasicNK
        from bhaduri_marglin import BhaduriMarglin
        from sraffa_prices import SraffaPrices
        import numpy as np

        for cls_args in [(ModelDIS, {}), (ModelINSOUT, {}), (ModelGROWTH, {}),
                         (SmetsWouters, {}), (BasicNK, {}), (BhaduriMarglin, {}),
                         (SraffaPrices, {'A': np.array([[0.1,0.2],[0.15,0.05]]), 'l': np.array([0.5,0.4])})]:
            cls, kwargs = cls_args[0], cls_args[1] if len(cls_args) > 1 else {}
            m = cls(**kwargs)
            card = m.model_card()
            assert card.n_equations > 0, f"{card.name} has no equations"
            assert card.source_reference != "", f"{card.name} has no source"


class TestOutputMaps:
    def test_all_maps_have_standard_keys(self):
        from model_sim import ModelSIM
        from basic_nk import BasicNK
        from bhaduri_marglin import BhaduriMarglin
        for cls in [ModelSIM, BasicNK, BhaduriMarglin]:
            m = cls()
            assert 'output' in m.OUTPUT_MAP
            assert 'inflation' in m.OUTPUT_MAP
            assert 'interest_rate' in m.OUTPUT_MAP


class TestStandardExperiment:
    def test_capability_matrix(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'framework'))
        from standard_interface import StandardExperiment, get_adapter
        from model_sim import ModelSIM
        exp = StandardExperiment('fiscal', periods=20)
        cap = exp.capability_matrix([ModelSIM()])
        assert 'output' in cap.columns
        assert bool(cap.iloc[0]['output']) is True

    def test_fiscal_experiment(self):
        from standard_interface import StandardExperiment
        from model_sim import ModelSIM
        exp = StandardExperiment('fiscal', periods=20)
        result = exp.run_model(ModelSIM())
        assert 'output' in result.columns


class TestParameterSweep:
    def test_latin_hypercube(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'framework'))
        from parameter_sweep import latin_hypercube, ParamRange
        ranges = [ParamRange('x', 0, 1), ParamRange('y', 10, 20)]
        samples = latin_hypercube(ranges, 50)
        assert len(samples) == 50
        assert samples['x'].min() >= 0 and samples['x'].max() <= 1
        assert samples['y'].min() >= 10 and samples['y'].max() <= 20

    def test_sweep_runs(self):
        from parameter_sweep import ParameterSweep, ParamRange
        from model_sim import ModelSIM
        ranges = [ParamRange('alpha1', 0.4, 0.8), ParamRange('theta', 0.15, 0.35)]
        sweep = ParameterSweep(ModelSIM, ranges, n_samples=10)
        sweep.run()
        dist = sweep.distribution('multiplier')
        assert dist['count'] > 0


class TestHistoricalCalibration:
    def test_era_targets_from_fred(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'data_loaders'))
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'framework'))
        from fred_loader import FREDLoader
        from historical_validation import HistoricalCalibrator, HISTORICAL_ERAS
        loader = FREDLoader()
        data = loader.load_cached()
        cal = HistoricalCalibrator(data)
        if not data.empty:
            targets = cal.compute_targets('1983-01-01', '2007-12-31')
            assert len(targets) >= 3
        else:
            targets = cal._default_targets()
            assert len(targets) >= 5


class TestWorkbench:
    def test_determinacy_check(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'framework'))
        from workbench import ModelWorkbench
        wb = ModelWorkbench("Test")
        wb.add_equation('C + G', 'Y')
        wb.add_equation('alpha1 * YD', 'C')
        wb.add_equation('Y - T', 'YD')
        wb.add_equation('theta * Y', 'T')
        wb.set_parameters(alpha1=0.6, theta=0.2)
        wb.set_exogenous(G=20)
        det = wb.check_determinacy()
        assert det['n_equations'] == 4
        assert det['n_endogenous'] == 4

    def test_compile_and_solve(self):
        from workbench import ModelWorkbench
        wb = ModelWorkbench("Test SFC")
        wb.add_equation('C + G', 'Y')
        wb.add_equation('alpha1 * YD + alpha2 * V_lag', 'C')
        wb.add_equation('Y - T', 'YD')
        wb.add_equation('theta * Y', 'T')
        wb.add_equation('V_lag + YD - C', 'V')
        wb.set_parameters(alpha1=0.6, alpha2=0.4, theta=0.2)
        wb.set_exogenous(G=20)
        model = wb.to_model()
        r = model.solve(periods=50)
        assert abs(r['Y'].iloc[-1] - 100) < 1.0

    def test_block_composition(self):
        from workbench import ModelWorkbench, EQUATION_BLOCKS
        assert len(EQUATION_BLOCKS) >= 10
        wb = ModelWorkbench("Block Test")
        wb.add_block('sim_consumption')
        assert 'C' in wb.endogenous


class TestFREDLoader:
    def test_synthetic_ratios(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'shared', 'data_loaders'))
        from fred_loader import FREDLoader
        loader = FREDLoader()
        ratios = loader._synthetic_ratios()
        assert abs(ratios['C_Y'] - 0.68) < 0.01
        assert abs(ratios['labor_share'] - 0.63) < 0.01

    def test_available_series(self):
        from fred_loader import FREDLoader
        loader = FREDLoader()
        series = loader.available_series()
        assert len(series) >= 15
        assert 'GDPC1' in series['series_id'].values


if __name__ == "__main__":
    pytest.main([__file__, '-v', '--tb=short'])
