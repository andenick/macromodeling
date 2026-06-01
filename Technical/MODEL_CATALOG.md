# Model Catalog

Inventory of macroeconomic models. Each entry tracks source, tradition, implementation status, and priority.

## Status Legend

- **Done**: Native Python implementation, verified with tests
- **Ext (Py)**: External Python package available and running
- **Ext (Dynare)**: External Dynare/MATLAB implementation (needs Octave)
- **Queued**: PDF acquired, awaiting equation extraction + implementation

---

## Stock-Flow Consistent (SFC)

### Godley-Lavoie Textbook Models

Source: Godley & Lavoie (2007, 2012) *Monetary Economics* (575pp, full PDF acquired)

| Model | Chapter | Description | Status | File |
|-------|---------|-------------|--------|------|
| SIM | Ch. 3 | Simplest model (3 sectors, pure flows) | **Done** | `model_sim.py` |
| PC | Ch. 4 | Portfolio choice (money + bonds) | **Done** | `model_pc.py` |
| LP | Ch. 5 | Liquidity preference (long bonds, capital gains) | **Done** | `model_lp.py` |
| SIMEX | Ch. 3 | SIM with adaptive expectations | **Done** | `model_simex.py` |
| REG | Ch. 6 | Multi-region model (N countries) | **Done** | `model_reg.py` |
| OPEN | Ch. 6 | Open economy (2 countries, trade, gold) | **Done** | `model_open.py` |
| BMW | Ch. 7 | Banks, money, wages (credit creation) | **Done** | `model_bmw.py` |
| BMWK | Ch. 7 | BMW with Kaleckian pricing | **Done** | `model_bmwk.py` |
| DIS | Ch. 9 | Inventories (disequilibrium) | **Done** | `model_dis.py` |
| DISINF | Ch. 9 | Inflation with inventories | **Done** | `model_disinf.py` |
| INSOUT | Ch. 10 | Full inside-outside money (80+ vars) | **Done** | `model_insout.py` |
| GROWTH | Ch. 11 | Steady-state growth (100+ vars) | **Done** | `model_growth.py` |

**12/12 Godley-Lavoie textbook models implemented.**

### Levy Institute Models

| Model | Description | Status | Source PDF |
|-------|-------------|--------|-----------|
| Levy SFC-3 | 3-sector US model (HH, Firms, Gov) | **Done** | `levy_sfc3.py` |
| Levy SFC-5 | 5-sector (+ Banks, RoW) | **Done** | `levy_sfc5.py` |
| Zezza US SAM | Strategic Analysis Model | **Done** | `zezza_us_sam.py` |

### Other SFC Models

| Model | Description | Status | File |
|-------|-------------|--------|------|
| Endogenous Money | Post-Keynesian horizontalist credit-money (Lavoie 2014) | **Done** | `endogenous_money.py` |

---

## DSGE

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| Basic NK-DSGE | Gali (2015) Ch. 3 | 3-equation (IS + Phillips + Taylor) | **Done** | `Models/DSGE/basic_nk.py` |
| Smets-Wouters | SW (2007) | Medium-scale estimated (7 shocks) | **Done** | `Models/DSGE/smets_wouters.py` |
| CEE | Christiano et al (2005) | Nominal rigidities, habit formation | **Ext (Dynare)** | mmb-rep |
| CEE 2005 | Christiano-Eichenbaum-Evans (2005) | Nominal rigidities, habit, investment adj costs | **Done** | `Models/DSGE/cee_2005.py` |
| NK with Capital | Fernandez-Villaverde & Rubio-Ramirez | NK + endogenous capital, Tobin's q | **Done** | `Models/DSGE/nk_capital.py` |
| Financial Frictions | Gertler-Kiyotaki (2010) | Banking sector, credit constraints | **Ext (Py)** | econpizza hank_banking.yml |
| NK with ZLB | Eggertsson-Woodford (2003) | Zero lower bound, liquidity trap | **Ext (Dynare)** | mmb-rep |

---

## New Keynesian

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| IS-LM-AS | Romer (2019) | Neoclassical synthesis | **Done** | `Models/NK/is_lm_as.py` |
| Hicks Cycle | Hicks (1950) | Multiplier-accelerator with floor/ceiling | **Done** | `Models/NK/hicks_cycle.py` |
| Taylor Rule | Taylor (1993) | Monetary policy reaction function | **Ext (Dynare)** | mmb-rep |
| NK Phillips Curve | Gali-Gertler (1999) | Hybrid Phillips curve estimation | **Ext (Dynare)** | mmb-rep |
| Sticky Info | Mankiw-Reis (2002) | Information rigidity model | **Ext (Dynare)** | mmb-rep |

---

## Real Business Cycle

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| Basic RBC | Kydland-Prescott (1982) | TFP shocks, business cycle moments | **Done** | `Models/RBC/basic_rbc.py` |
| KPR | King-Plosser-Rebelo (1988) | Production-based asset pricing | **Done** | `Models/RBC/kpr.py` |
| Solow Growth | Solow (1956) | Exogenous growth, golden rule | **Done** | `Models/RBC/solow.py` |
| Hansen | Hansen (1985) | Indivisible labor | **Ext (Py)** | Quantitative-Macro-Models |

---

## VAR / SVAR / BVAR

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| Cholesky VAR | Sims (1980) | Recursive identification | **Done** | `Models/VAR/cholesky_var.py` |
| Sign Restrictions | Uhlig (2005) | Agnostic identification (rotation) | **Done** | `Models/VAR/sign_restrictions.py` |
| Narrative/Proxy | Romer-Romer (2004) | External instrument SVAR | **Done** | `Models/VAR/narrative_var.py` |
| Blanchard-Quah | BQ (1989) | Long-run restrictions (AD/AS) | **Done** | `blanchard_quah.py` |
| BVAR Minnesota | Doan-Litterman-Sims (1984) | Bayesian shrinkage | **Ext (Py)** | statsmodels, pydsge |

---

## Heterogeneous Agent

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| Aiyagari | Aiyagari (1994) | Incomplete markets, stationary equil. | **Done** | `Models/HetAgent/aiyagari.py` |
| HANK 1-Asset | Kaplan et al (2018) | Heterogeneous agent NK, one bond | **Done** | `Models/HetAgent/hank_one_asset.py` |
| Krusell-Smith | KS (1998) | Aggregate uncertainty, ALM | **Done** | `Models/HetAgent/krusell_smith.py` |
| Buffer-Stock | Carroll (1997) | EGM, target wealth ratio | **Done** | `Models/HetAgent/buffer_stock.py` |
| HANK 2-Asset | Kaplan et al (2018) | Two-asset HANK | **Ext (Py)** | econpizza hank2.yml |

---

## Input-Output

| Model | Source | Description | Status | File / External |
|-------|--------|-------------|--------|----------------|
| Pasinetti Prices | Pasinetti (1981) | Cost-push price determination | **Done** | `Models/IO/pasinetti_prices.py` |
| Structural Change | Pasinetti (1981) | Multi-sector growth, Engel curves | **Done** | `Models/IO/structural_change.py` |
| Lewis Dual Economy | Lewis (1954) | Surplus labour, turning point | **Done** | `Models/IO/lewis_dual.py` |
| Empirical I-O | Miller & Blair (2009) | Leontief inverse, multiplier analysis | **Done** | `Models/IO/empirical_io.py` |
| Leontief Open | Leontief (1986) | Open model with final demand | **Ext (Py)** | iopy |
| WIOD Analysis | Timmer et al (2015) | Global value chain decomposition | **Ext (Py)** | iopy (OECD data) |

---

## Kaleckian

| Model | Source | Description | Status | File |
|-------|--------|-------------|--------|------|
| Bhaduri-Marglin | BM (1990) | Wage-led vs profit-led growth | **Done** | `bhaduri_marglin.py` |
| Goodwin Cycle | Goodwin (1967) | Predator-prey growth cycle | **Done** | `goodwin_cycle.py` |
| Neo-Kaleckian | Lavoie (2014) Ch. 6 | Canonical growth-distribution + debt | **Done** | `neo_kaleckian.py` |
| Financialization | Hein (2012) | Shareholder value, debt regimes | **Done** | `financialization.py` |
| Open Kaleckian | Blecker (2011) | Open economy with trade | **Done** | `open_kaleckian.py` |
| Kaldor Cycle | Kaldor (1940) / Bischi (2001) | Nonlinear sigmoid investment, limit cycles | **Done** | `kaldor_cycle.py` |
| Conflict Inflation | Rowthorn (1977) | Wage-price spiral, NAIRU | **Done** | `conflict_inflation.py` |

---

## Sraffian / Classical-Marxian

| Model | Source | Description | Status | File |
|-------|--------|-------------|--------|------|
| Sraffa Prices | Sraffa (1960) | Single-product prices of production | **Done** | `sraffa_prices.py` |
| Supermultiplier | Serrano (1995) | Demand-led growth, normal utilisation | **Done** | `supermultiplier.py` |
| Joint Production | Sraffa (1960) Pt. II | Non-square systems, fixed capital | **Done** | `joint_production.py` |
| Shaikh Regulating | Shaikh (2016) | Turbulent profit rate equalisation | **Done** | `shaikh_regulating.py` |
| Wage-Profit Frontier | Kurz-Salvadori (1995) | Choice of technique, reswitching | **Done** | `wage_profit_frontier.py` |

---

## Agent-Based

| Model | Source | Description | Status | File |
|-------|--------|-------------|--------|------|
| K+S Baseline | Dosi et al (2010) | Keynes+Schumpeter, 2-sector ABM | **Done** | `ks_baseline.py` |
| SFC-ABM | Caiani et al (2016) | Agent-based with SFC consistency | **Done** | `sfc_abm.py` |
| Exhaustible Res. | Kurz-Salvadori (1995) Ch 12 | Hotelling royalty in Sraffian framework | **Done** | `exhaustible_resources.py` |

---

## Overlapping Generations (OG)

| Model | Source | Description | Status | File |
|-------|--------|-------------|--------|------|
| Diamond OLG | Diamond (1965) | Two-period OLG, capital market equilibrium | **Done** | `Models/OG/diamond_olg.py` |

---

## Agent-Based

| Model | Source | Description | Status | File |
|-------|--------|-------------|--------|------|
| K+S Baseline | Dosi et al (2010) | Keynes+Schumpeter, 2-sector ABM | **Done** | `ks_baseline.py` |
| SFC-ABM | Caiani et al (2016) | Agent-based with SFC consistency | **Done** | `sfc_abm.py` |
| EURACE | Dawid et al (2019) | Multi-country European ABM | Reference only | Too complex for standalone |

---

## Summary Statistics

| Tradition | Total | Done | Ext (Py) | Ext (Dynare) | Queued | Reference |
|-----------|-------|------|----------|--------------|--------|-----------|
| SFC | 16 | 16 | 0 | 0 | 0 | 0 |
| DSGE | 7 | 4 | 1 | 2 | 0 | 0 |
| NK | 5 | 2 | 0 | 3 | 0 | 0 |
| RBC | 4 | 3 | 1 | 0 | 0 | 0 |
| VAR | 5 | 4 | 1 | 0 | 0 | 0 |
| Het. Agent | 5 | 4 | 1 | 0 | 0 | 0 |
| I-O | 6 | 4 | 2 | 0 | 0 | 0 |
| Kaleckian | 7 | 7 | 0 | 0 | 0 | 0 |
| Sraffian | 6 | 6 | 0 | 0 | 0 | 0 |
| OG | 1 | 1 | 0 | 0 | 0 | 0 |
| ABM | 3 | 2 | 0 | 0 | 0 | 1 |
| **Total** | **65** | **53** | **6** | **5** | **0** | **1** |

**53 native + 6 Ext(Py) + 5 Ext(Dynare) = 64 models with code. 1 reference only.**

---

*Last Updated: 2026-05-05*
*53 native models | 150/150 tests | 27 repos | 11 traditions | 25 FRED series | Analysis Engine v2 | All models have OUTPUT_MAP*
