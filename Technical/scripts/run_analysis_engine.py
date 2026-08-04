"""
MacroModeling Analysis Engine — Integration Script
=====================================================

Runs all three analytical modes:
1. Comparability: StandardExperiment across traditions
2. Variability: ParameterSweep with LHS
3. Historical: Calibration and forecast tests

Usage: python Technical/scripts/run_analysis_engine.py [mode]
  mode: compare | sweep | historical | all
"""

import sys, os
import numpy as np
import pandas as pd

base = os.path.join(os.path.dirname(__file__), '..')
for subdir in ['Models/SFC/godley_lavoie', 'Models/SFC/levy_institute', 'Models/SFC',
               'Models/DSGE', 'Models/RBC', 'Models/NK', 'Models/Kaleckian',
               'Models/Sraffian', 'Models/HetAgent', 'Models/OG', 'Models/IO',
               'Models/ABM', 'Models/VAR', 'shared', 'shared/framework',
               'shared/data_loaders']:
    sys.path.insert(0, os.path.join(base, subdir))


def load_models():
    """Load representative models from each tradition."""
    models = {}

    # SFC (8 representative)
    from model_sim import ModelSIM
    from framework.solver import simulate_model
    models['SIM'] = ModelSIM()
    from model_dis import ModelDIS
    models['DIS'] = ModelDIS()
    from model_insout import ModelINSOUT
    models['INSOUT'] = ModelINSOUT()
    from endogenous_money import EndogenousMoney
    models['EndogMoney'] = EndogenousMoney()
    from model_bmw import ModelBMW
    models['BMW'] = ModelBMW()

    try:
        from levy_sfc3 import LevySFC3
        models['LevySFC3'] = LevySFC3()
    except Exception:
        pass

    # DSGE (4)
    from basic_nk import BasicNK
    models['BasicNK'] = BasicNK()
    from smets_wouters import SmetsWouters
    models['SmetsWouters'] = SmetsWouters()
    from cee_2005 import CEE2005
    models['CEE2005'] = CEE2005()
    from nk_capital import NKCapital
    models['NKCapital'] = NKCapital()

    # NK (2)
    from is_lm_as import ISLMAS
    models['ISLMAS'] = ISLMAS()
    from hicks_cycle import HicksCycle
    models['Hicks'] = HicksCycle()

    # RBC (3)
    from basic_rbc import BasicRBC
    models['RBC'] = BasicRBC()
    from solow import SolowGrowth
    models['Solow'] = SolowGrowth()
    from kpr import KPR
    models['KPR'] = KPR()

    # Kaleckian (7)
    from bhaduri_marglin import BhaduriMarglin
    models['BhaduriMarglin'] = BhaduriMarglin()
    from goodwin_cycle import GoodwinCycle
    models['Goodwin'] = GoodwinCycle()
    from kaldor_cycle import KaldorCycle
    models['Kaldor'] = KaldorCycle()
    from neo_kaleckian import NeoKaleckian
    models['NeoKaleckian'] = NeoKaleckian()
    from open_kaleckian import OpenKaleckian
    models['OpenKaleckian'] = OpenKaleckian()
    from financialization import Financialization
    models['Financialization'] = Financialization()
    from conflict_inflation import ConflictInflation
    models['ConflictInflation'] = ConflictInflation()

    # Sraffian (1 — supermultiplier is the dynamic one)
    from supermultiplier import SraffianSupermultiplier
    models['Supermultiplier'] = SraffianSupermultiplier()

    # OG (1)
    from diamond_olg import DiamondOLG
    models['DiamondOLG'] = DiamondOLG()

    # IO (1)
    from lewis_dual import LewisDualEconomy
    models['Lewis'] = LewisDualEconomy()

    # ABM (2)
    from ks_baseline import KSBaseline
    models['KSBaseline'] = KSBaseline(n_firms=30)
    from sfc_abm import SFC_ABM
    models['SFC_ABM'] = SFC_ABM(n_hh=50, n_firms=10)

    return models


def load_all_53():
    """Load all 53 native models."""
    models = load_models()  # Gets 27 dynamic models

    # Add remaining SFC/GL models
    from model_sim import ModelSIM; from framework.solver import simulate_model
    models['SIM'] = ModelSIM()
    from model_simex import ModelSIMEX; models['SIMEX'] = ModelSIMEX()
    from model_pc import ModelPC; models['PC'] = ModelPC()
    from model_lp import ModelLP; models['LP'] = ModelLP()
    from model_bmwk import ModelBMWK; models['BMWK'] = ModelBMWK()
    from model_disinf import ModelDISINF; models['DISINF'] = ModelDISINF()
    from model_open import ModelOPEN; models['OPEN'] = ModelOPEN()
    from model_reg import ModelREG; models['REG'] = ModelREG()
    try:
        from levy_sfc5 import LevySFC5; models['LevySFC5'] = LevySFC5()
    except: pass
    try:
        from zezza_us_sam import ZezzaUSSAM; models['ZezzaSAM'] = ZezzaUSSAM()
    except: pass

    # Sraffian static models
    import numpy as _np
    from sraffa_prices import SraffaPrices
    models['SraffaPrices'] = SraffaPrices(_np.array([[0.1,0.2],[0.15,0.05]]), _np.array([0.5,0.4]))
    from joint_production import JointProduction
    models['JointProduction'] = JointProduction(_np.array([[0.1,0.2],[0.15,0.05]]), _np.eye(2), _np.array([0.5,0.4]))
    from wage_profit_frontier import WageProfitFrontier
    models['WageProfitFrontier'] = WageProfitFrontier([
        {'A': _np.array([[0.3,0.1],[0.1,0.2]]), 'l': _np.array([0.5,0.5]), 'name': 'a'},
        {'A': _np.array([[0.1,0.3],[0.2,0.1]]), 'l': _np.array([0.6,0.3]), 'name': 'b'},
    ])
    from shaikh_regulating import ShaikhRegulating; models['ShaikhRegulating'] = ShaikhRegulating()
    from exhaustible_resources import ExhaustibleResources; models['ExhaustibleRes'] = ExhaustibleResources()

    # IO static
    from pasinetti_prices import PasinettiPrices
    models['PasinettiPrices'] = PasinettiPrices(_np.array([[0.1,0.2],[0.15,0.05]]), _np.array([0.5,0.4]), _np.array([2.0,3.0]))
    from structural_change import StructuralChange; models['StructuralChange'] = StructuralChange()
    from empirical_io import EmpiricalIO; models['EmpiricalIO'] = EmpiricalIO()

    # VAR (need synthetic data)
    import pandas as _pd
    _vd = _pd.DataFrame(_np.random.RandomState(42).randn(200,3), columns=['y','p','i'])
    from cholesky_var import CholeskyVAR; models['CholeskyVAR'] = CholeskyVAR(_vd, lags=2)
    from sign_restrictions import SignRestrictionsVAR
    models['SignRestrictions'] = SignRestrictionsVAR(_vd, lags=2, restrictions={'y':('-',2)})
    from narrative_var import NarrativeVAR
    models['NarrativeVAR'] = NarrativeVAR(_vd, _pd.Series(_np.random.randn(200)), lags=2, instrument_var=2)
    from blanchard_quah import BlanchardQuahVAR; models['BlanchardQuah'] = BlanchardQuahVAR()

    return models


def run_comparability():
    """Phase 1: Cross-tradition fiscal multiplier comparison."""
    from standard_interface import StandardExperiment, get_adapter

    print("=" * 70)
    print("PHASE 1: COMPARABILITY — Fiscal Shock Across Traditions")
    print("=" * 70)

    models = load_all_53()
    exp = StandardExperiment(shock_type='fiscal', periods=40)

    for name, model in models.items():
        print(f"  Running {name}...", end=" ")
        exp.run_model(model, label=name)
        print("done")

    # Capability matrix
    cap = exp.capability_matrix(list(models.values()))
    print("\n--- Capability Matrix ---")
    print(cap.to_string(index=False))

    # Multiplier table
    mult = exp.multiplier_table()
    if not mult.empty:
        print("\n--- Fiscal Multipliers ---")
        print(mult.round(3).to_string())

    # Save
    out_dir = os.path.join(base, '..', 'Outputs', 'Comparisons')
    os.makedirs(out_dir, exist_ok=True)
    cap.to_csv(os.path.join(out_dir, 'capability_matrix.csv'), index=False)
    if not mult.empty:
        mult.to_csv(os.path.join(out_dir, 'fiscal_multipliers.csv'))

    return exp


def run_variability():
    """Phase 2: Parameter sweep for key models."""
    from parameter_sweep import ParameterSweep, PARAM_SPACES, ParamRange

    print("\n" + "=" * 70)
    print("PHASE 2: VARIABILITY — Parameter Sweep Distributions")
    print("=" * 70)

    results_summary = {}

    # SFC - ModelSIM
    from model_sim import ModelSIM
    if 'ModelSIM' in PARAM_SPACES and PARAM_SPACES['ModelSIM']:
        print("\n  Sweeping ModelSIM (SFC)...")
        sweep = ParameterSweep(ModelSIM, PARAM_SPACES['ModelSIM'], n_samples=200)
        sweep.run()
        dist = sweep.distribution('multiplier')
        sens = sweep.sensitivity('multiplier')
        results_summary['ModelSIM'] = dist
        print(f"    Multiplier range: [{dist.get('p5', '?'):.2f}, {dist.get('p95', '?'):.2f}]")
        print(f"    Most sensitive param: {sens.iloc[0]['parameter'] if len(sens) > 0 else 'N/A'}")

    # NK - BasicNK
    from basic_nk import BasicNK
    if 'BasicNK' in PARAM_SPACES and PARAM_SPACES['BasicNK']:
        print("\n  Sweeping BasicNK (DSGE)...")
        def nk_metric(model, periods, shock_pct):
            irf = model.solve(periods=20, shock_size=0.25)
            return {'multiplier': -irf['x'].iloc[0] / 0.25, 'ss_output': 0}
        sweep = ParameterSweep(BasicNK, PARAM_SPACES['BasicNK'], n_samples=200)
        sweep.run(metric_fn=nk_metric)
        dist = sweep.distribution('multiplier')
        sens = sweep.sensitivity('multiplier')
        results_summary['BasicNK'] = dist
        print(f"    Output gap response range: [{dist.get('p5', '?'):.2f}, {dist.get('p95', '?'):.2f}]")
        print(f"    Most sensitive param: {sens.iloc[0]['parameter'] if len(sens) > 0 else 'N/A'}")

    # Kaleckian - BhaduriMarglin
    from bhaduri_marglin import BhaduriMarglin
    if 'BhaduriMarglin' in PARAM_SPACES and PARAM_SPACES['BhaduriMarglin']:
        print("\n  Sweeping BhaduriMarglin (Kaleckian)...")
        def bm_metric(model, periods, shock_pct):
            try:
                ss = model.get_steady_state()
                regime = model.classify_regime()
                return {'multiplier': ss['g'], 'ss_output': ss['u'],
                        'regime': 1 if regime[0] == 'wage-led' else 0}
            except Exception:
                return {'multiplier': np.nan, 'ss_output': np.nan, 'regime': np.nan}
        sweep = ParameterSweep(BhaduriMarglin, PARAM_SPACES['BhaduriMarglin'], n_samples=300)
        sweep.run(metric_fn=bm_metric)
        dist = sweep.distribution('multiplier')
        results_summary['BhaduriMarglin'] = dist
        regime_pct = sweep.outcomes['regime'].mean() * 100 if 'regime' in sweep.outcomes.columns else 0
        print(f"    Growth rate range: [{dist.get('p5', '?'):.4f}, {dist.get('p95', '?'):.4f}]")
        print(f"    Wage-led: {regime_pct:.0f}% of parameter space")

    # RBC - Solow
    from solow import SolowGrowth
    if 'SolowGrowth' in PARAM_SPACES and PARAM_SPACES['SolowGrowth']:
        print("\n  Sweeping SolowGrowth (RBC)...")
        def solow_metric(model, periods, shock_pct):
            ss = model.get_steady_state()
            return {'multiplier': ss['y'], 'ss_output': ss['k']}
        sweep = ParameterSweep(SolowGrowth, PARAM_SPACES['SolowGrowth'], n_samples=200)
        sweep.run(metric_fn=solow_metric)
        dist = sweep.distribution('multiplier')
        sens = sweep.sensitivity('multiplier')
        results_summary['SolowGrowth'] = dist
        print(f"    SS output range: [{dist.get('p5', '?'):.2f}, {dist.get('p95', '?'):.2f}]")
        print(f"    Most sensitive param: {sens.iloc[0]['parameter'] if len(sens) > 0 else 'N/A'}")

    # Save
    out_dir = os.path.join(base, '..', 'Outputs', 'Data')
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results_summary).to_csv(os.path.join(out_dir, 'parameter_sweep_summary.csv'))

    return results_summary


def run_historical():
    """Phase 3: Historical calibration.

    Uses the FRED cache when it is populated; falls back to synthetic ratios
    otherwise, and says so loudly. A synthetic run is not an empirical result.
    """
    from fred_loader import FREDLoader
    from historical_validation import HistoricalCalibrator, HISTORICAL_ERAS

    print("\n" + "=" * 70)
    print("PHASE 3: HISTORICAL — Era-Based Calibration")
    print("=" * 70)

    # Use the loader's own cache location ($DATA_ROOT/FRED, else Inputs/FRED).
    # Passing a different directory here silently degraded this phase to
    # synthetic ratios for everyone, because nothing ever wrote to it.
    loader = FREDLoader()
    data = loader.load_cached()

    if data.empty:
        print(f"  !! No FRED data cached under {loader.cache_dir}.")
        print("  !! PHASE 3 IS RUNNING ON SYNTHETIC RATIOS - these are stylised")
        print("  !! post-war averages, not observations, and nothing below is an")
        print("  !! empirical result. Set FRED_API_KEY (see .env.example) and")
        print("  !! fetch the series to run this phase against data.")
        ratios = loader._synthetic_ratios()
        print(f"  Synthetic (NOT observed) targets: {ratios}")

        # Demonstrate era-based analysis with default targets
        print("\n  --- Era Analysis (default targets) ---")
        from model_sim import ModelSIM
        from framework.solver import simulate_model

        for era_name, era in HISTORICAL_ERAS.items():
            print(f"\n  {era['label']}:")
            print(f"    Features: {era['features']}")

            # Use default calibration for each era
            model = ModelSIM()
            r = simulate_model(model, periods=100)
            ss_Y = r['Y'].iloc[-1]
            print(f"    SIM baseline Y* = {ss_Y:.1f}")
    else:
        print(f"  Loaded {len(data.columns)} FRED series, {len(data)} observations "
              f"from {loader.cache_dir}")
        calibrator = HistoricalCalibrator(data)

        for era_name, era in HISTORICAL_ERAS.items():
            targets = calibrator.compute_targets(era['start'], era['end'])
            print(f"\n  {era['label']}:")
            for t in targets[:5]:
                print(f"    {t.name}: {t.value:.4f} ({t.source})")

    return data


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'

    if mode in ('compare', 'all'):
        run_comparability()

    if mode in ('sweep', 'all'):
        run_variability()

    if mode in ('historical', 'all'):
        run_historical()

    print("\n" + "=" * 70)
    print("Analysis engine complete.")
    print("=" * 70)
