# Model Taxonomy

Classification of macroeconomic model families targeted for implementation. For each tradition: theoretical foundation, canonical equations, data requirements, and key papers to process.

---

## 1. Stock-Flow Consistent (SFC)

**Core idea**: Every flow comes from somewhere and goes somewhere. All stocks and flows are tracked in interlocking balance sheets and transaction flow matrices, ensuring complete accounting consistency.

**Canonical framework**:
- Balance sheet matrix (stocks)
- Transaction flow matrix (flows)
- Change in stocks = flows identity
- Iterative solution (Gauss-Seidel) for simultaneous equations

**Key equations** (Model SIM as simplest case):
- Y = C + G (output identity)
- C = alpha1 * YD + alpha2 * H(-1) (consumption)
- H = H(-1) + YD - C (wealth accumulation)

**Data requirements**: Z.1 Financial Accounts (sectoral balance sheets), BEA NIPA (flows), FRED (interest rates, prices)

**Key references**:
- Godley & Lavoie (2007, 2012) *Monetary Economics* -- 12 textbook models
- Zezza, G. -- Levy Institute Strategic Analysis EViews models
- Nikiforos & Zezza (2017) -- Stock-flow consistent macro models: a survey
- Caverzasi & Godin (2015) -- Post-Keynesian SFC modeling: a survey

**Sub-families**:
- **Textbook models** (SIM, PC, LP, REG, OPEN, BMW, BMWK, DIS, DISINF, GROWTH, INSOUT)
- **Levy Strategic Analysis** (US macro, 5-sector, open economy)
- **European SFC** (multi-country, Eurozone models)

---

## 2. Dynamic Stochastic General Equilibrium (DSGE)

**Core idea**: Representative agents optimize intertemporally subject to budget constraints, with rational expectations and market clearing. Exogenous shocks drive business cycles through propagation mechanisms.

**Canonical framework**:
- Household Euler equation
- Firm production function + cost minimization
- Monetary policy rule (Taylor rule)
- Log-linearization around steady state
- Blanchard-Kahn solution method

**Key equations** (basic NK-DSGE):
- Euler: 1 = beta * E[R_t * (C_{t+1}/C_t)^{-sigma}]
- Phillips curve: pi_t = beta * E[pi_{t+1}] + kappa * x_t
- Taylor rule: i_t = phi_pi * pi_t + phi_x * x_t

**Data requirements**: GDP, consumption, investment, hours, wages, inflation, interest rates (all FRED)

**Key references**:
- Smets & Wouters (2003, 2007) -- Medium-scale estimated DSGE
- Christiano, Eichenbaum & Evans (2005) -- Nominal rigidities
- Gali (2015) *Monetary Policy, Inflation, and the Business Cycle* -- textbook
- An & Schorfheide (2007) -- Bayesian estimation

---

## 3. New Keynesian (NK)

**Core idea**: Keynesian demand-side mechanisms in a micro-founded framework with nominal rigidities (sticky prices/wages), imperfect competition, and a role for monetary policy.

**Canonical framework**:
- IS curve (dynamic)
- New Keynesian Phillips Curve
- Monetary policy rule
- Can be solved as small linear system or as full DSGE

**Key equations** (3-equation NK):
- IS: x_t = E[x_{t+1}] - (1/sigma)(i_t - E[pi_{t+1}] - r_n)
- NKPC: pi_t = beta * E[pi_{t+1}] + kappa * x_t
- Taylor: i_t = r_n + phi_pi * pi_t + phi_x * x_t

**Data requirements**: Same as DSGE (macro aggregates, interest rates, inflation)

**Key references**:
- Woodford (2003) *Interest and Prices*
- Clarida, Gali & Gertler (1999) -- Science of monetary policy
- Mankiw & Reis (2002) -- Sticky information
- Romer (2019) *Advanced Macroeconomics* chapters 6-7, 12

---

## 4. Real Business Cycle (RBC)

**Core idea**: Business cycles are optimal responses to real (technology) shocks. Fluctuations arise from intertemporal substitution of labor and consumption in response to productivity changes.

**Canonical framework**:
- Social planner's problem (or competitive equilibrium)
- Cobb-Douglas production
- TFP shocks (AR(1) process)
- Calibration to long-run averages

**Key equations**:
- Y_t = A_t * K_t^alpha * L_t^{1-alpha}
- ln(A_t) = rho * ln(A_{t-1}) + epsilon_t
- Euler: U'(C_t) = beta * E[U'(C_{t+1}) * (1 + r_{t+1} - delta)]

**Data requirements**: Output, consumption, investment, hours, TFP (BLS, Penn World Table)

**Key references**:
- Kydland & Prescott (1982) -- Time to build
- Hansen (1985) -- Indivisible labor
- King, Plosser & Rebelo (1988) -- Production, growth, business cycles
- Cooley & Prescott (1995) -- Economic growth and business cycles

---

## 5. Vector Autoregression (VAR / SVAR / BVAR)

**Core idea**: Atheoretical multivariate time-series framework. Let the data speak through reduced-form dynamics, then impose minimal identifying restrictions to recover structural shocks.

**Canonical framework**:
- Reduced form: Y_t = A_1 Y_{t-1} + ... + A_p Y_{t-p} + u_t
- Structural identification (Cholesky, short/long-run restrictions, sign restrictions, narrative)
- Impulse response functions, forecast error variance decomposition

**Key equations**:
- Reduced form VAR(p)
- B_0 Y_t = B_1 Y_{t-1} + ... + epsilon_t (structural form)
- Identification: B_0^{-1} * Sigma_u = Sigma_epsilon (restrictions needed)

**Data requirements**: Macro time series at quarterly/monthly frequency (FRED: GDP, inflation, interest rates, money supply, exchange rates)

**Key references**:
- Sims (1980) -- Macroeconomics and reality
- Blanchard & Quah (1989) -- Dynamic effects of AD/AS disturbances
- Uhlig (2005) -- Sign restrictions
- Kilian & Lutkepohl (2017) *Structural Vector Autoregressive Analysis*
- Antolin-Diaz & Rubio-Ramirez (2018) -- Narrative sign restrictions

---

## 6. Input-Output (I-O)

**Core idea**: Track inter-industry flows in the economy. Total output of each industry must equal intermediate demand from all industries plus final demand. Leontief inverse gives total requirements.

**Canonical framework**:
- Input-output table (Use/Make or Supply/Use)
- Technical coefficients matrix A
- Leontief inverse (I - A)^{-1}
- Multiplier analysis, linkage analysis

**Key equations**:
- x = Ax + f (balance equation)
- x = (I - A)^{-1} f (Leontief solution)
- Price model: p = (I - A')^{-1} v (cost-push)

**Data requirements**: BEA I-O tables, WIOD (World Input-Output Database), OECD ICIO tables

**Key references**:
- Leontief (1986) *Input-Output Economics*
- Pasinetti (1981) *Structural Change and Economic Growth*
- Miller & Blair (2009) *Input-Output Analysis*
- Dietzenbacher & Lahr (2013) -- Wassily Leontief and I-O economics

---

## 7. Kaleckian

**Core idea**: Growth and distribution are jointly determined. Investment drives output (principle of effective demand), and functional income distribution (wages vs profits) feeds back to growth through differential savings propensities and demand regimes.

**Canonical framework**:
- Mark-up pricing over unit labor costs
- Independent investment function (animal spirits, capacity utilization, profit rate)
- Paradox of thrift / paradox of costs
- Wage-led vs profit-led demand regimes

**Key equations**:
- r = m * u (profit rate = margin times utilization)
- g_s = s_pi * r (saving = propensity * profit rate)
- g_i = gamma_0 + gamma_u * u + gamma_r * r (investment)
- Equilibrium: g_s = g_i

**Data requirements**: Profit share, capacity utilization (Fed), investment rates, wage data (BLS)

**Key references**:
- Bhaduri & Marglin (1990) -- Unemployment and the real wage
- Lavoie (2014) *Post-Keynesian Economics: New Foundations* ch. 6
- Blecker (2016) -- Wage-led vs profit-led demand regimes
- Hein (2014) *Distribution and Growth After Keynes*

---

## 8. Sraffian / Classical-Marxian

**Core idea**: Prices of production determined by technology (input-output coefficients) and distribution (wage or profit rate). Long-period equilibrium with uniform profit rates across industries. Emphasis on reproduction and surplus.

**Canonical framework**:
- Sraffa price system: p = (1+r)(Ap + wl)
- Standard commodity and invariable measure of value
- Wage-profit frontier
- Marx: transformation problem, tendential fall in profit rate

**Key equations**:
- p = (1+r)Ap + wl (prices of production)
- Classical wage-profit curve: w = f(r) (inverse relation)
- Shaikh: regulating capitals, real competition

**Data requirements**: I-O tables (BEA), sectoral profit rates, capital stock data, wage bills by industry

**Key references**:
- Sraffa (1960) *Production of Commodities by Means of Commodities*
- Shaikh (2016) *Capitalism: Competition, Conflict, Crises* -- appendices
- Pasinetti (1977) *Lectures on the Theory of Production*
- Kurz & Salvadori (1995) *Theory of Production*

---

## 9. Agent-Based Models (ABM)

**Core idea**: Heterogeneous agents interact according to behavioral rules. Macro phenomena emerge from micro interactions without requiring equilibrium or representative agents. Captures path dependence, crises, and distributional dynamics.

**Canonical framework**:
- Agent populations (households, firms, banks)
- Behavioral rules (bounded rationality, heuristics)
- Interaction protocols (markets, networks)
- Simulation-based analysis (no closed-form solution)

**Data requirements**: Distributional data (SCF, CPS), firm-level data, network structure data

**Key references**:
- Dosi et al (2010, 2013, 2015) -- K+S model family
- Caiani et al (2016) -- Agent-based SFC models
- Dawid et al (2019) -- EURACE macroeconomic model
- Fagiolo & Roventini (2017) -- Macro policy in ABMs

---

## 10. Heterogeneous Agent (HA)

**Core idea**: Agents face idiosyncratic risk with incomplete insurance markets. Aggregate outcomes depend on the wealth distribution, not just means. Nests RANK models as special cases.

**Canonical framework**:
- Household Bellman equation with borrowing constraint
- Stationary distribution from forward iteration
- General equilibrium via market clearing

**Key references**:
- Aiyagari (1994) -- incomplete markets, stationary equilibrium
- Krusell & Smith (1998) -- aggregate uncertainty, approximate aggregation
- Kaplan, Moll & Violante (2018) -- HANK monetary policy
- Carroll (1997) -- buffer-stock consumption, EGM

---

## 11. Overlapping Generations (OG)

**Core idea**: Agents live for finite periods, creating intergenerational transfers, dynamic inefficiency, and Ricardian non-equivalence. Natural framework for pensions, social security, and fiscal sustainability.

**Canonical framework**:
- Two-period or multi-period agent lifetimes
- Capital market equilibrium: K_{t+1} = aggregate savings
- Steady state via fixed-point iteration

**Key references**:
- Samuelson (1958) -- pure exchange OLG
- Diamond (1965) -- OLG with capital accumulation
- Auerbach & Kotlikoff (1987) -- multi-period computational OLG
- OG-Core (PSL models) -- policy-oriented OLG

---

## Cross-Tradition Comparisons

Key research questions for cross-tradition studies:

1. **Fiscal policy transmission**: How does a $1 increase in G propagate through SFC vs DSGE vs NK vs VAR?
2. **Monetary policy**: Interest rate changes in SFC (portfolio rebalancing) vs NK (Euler equation) vs VAR (identified shocks)
3. **Distribution and growth**: Kaleckian wage-led/profit-led vs RBC labor supply vs SFC sectoral balances
4. **Crisis dynamics**: SFC Minsky cycles vs DSGE financial frictions vs ABM emergent crises
5. **Long-run growth**: Sraffian accumulation vs RBC balanced growth vs Kaleckian growth regimes

---

*Last Updated: 2026-04-14*
