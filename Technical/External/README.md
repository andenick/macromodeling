# External Model Implementations

A survey of the open-source macroeconomic modelling projects this library reads
alongside its own implementations. **None of them are required** to run anything
in this repository — `Technical/requirements.txt` lists only what is actually
imported here. Install any of the projects below from their own upstream source
if you want to work with them; treat them as read-only references.

Every entry links to its upstream repository. Where this project keeps local
clones for reference, they live in a gitignored `Inputs/External_Code/` tree that
is not published here.

## Python Packages (pip-installed in your virtual environment)

| Package | Import | Tradition | Models Available | Source |
|---------|--------|-----------|-----------------|--------|
| **econ-ark (HARK)** | `import HARK` | Het. Agent | ConsIndShock, ConsAggShock, Portfolio, lifecycle | github.com/econ-ark/HARK |
| **econpizza** | `import econpizza` | DSGE/HANK | NK DSGE, HANK 1-asset, HANK 2-asset, BNK, climate | github.com/gboehl/econpizza |
| **gEconpy** | `import gEconpy` | DSGE | Any .GCN model, auto FOC, Bayesian estimation (PyMC) | github.com/jessegrabowski/gEconpy |
| **sequence_jacobian** | `import sequence_jacobian` | HANK/SSJ | Krusell-Smith, HANK, RBC, any HA model | github.com/shade-econ/sequence-jacobian |
| **quantecon** | `import quantecon` | General | Markov chains, DP, linear algebra, distributions | github.com/QuantEcon/QuantEcon.py |
| **sfc_models** | `import sfc_models` | SFC | Godley-Lavoie models, multi-country | github.com/brianr747/SFC_models |
| **pysolve3** | `from pysolve3.model import Model` | SFC | Any SFC equation system | github.com/gpetrini/pysolve3 |
| **statsmodels** | `from statsmodels.tsa.api import VAR` | VAR | VAR, SVAR, VECM, ARIMA, state space | statsmodels.org |
| **numba** | `import numba` | Infra | JIT compilation for numerical code | numba.pydata.org |
| **jax** | `import jax` | Infra | Automatic differentiation (econpizza backend) | github.com/jax-ml/jax |
| **fredapi** | `import fredapi` | Data | FRED economic data access | github.com/mortada/fredapi |

## Reference Projects (upstream sources)

### SFC Tradition
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `monetary-economics/` | Python (IPython notebooks) | Complete Godley-Lavoie Ch 3-10: SIM, SIMEX, PC, LP, REG, OPEN, BMW, BMWK, DIS, DISINF, INSOUT | https://github.com/kennt/monetary-economics |
| `SFC_models/` | Python (pip: sfc_models) | Alternative SFC framework, algorithmic equation generation | https://github.com/brianr747/SFC_models |
| `pysolve3/` | Python (pip: pysolve3) | SFC equation solver, iterative convergence | https://github.com/gpetrini/pysolve3 |

### DSGE / New Keynesian
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `econpizza/` | Python (JAX) | Nonlinear DSGE, HANK (1-asset, 2-asset), examples in YAML | https://github.com/gboehl/econpizza |
| `gEconpy/` | Python (PyMC) | DSGE toolkit with auto FOC derivation, .GCN model files | https://github.com/jessegrabowski/gEconpy |
| `pydsge/` | Python (PyMC) | DSGE with occasionally binding constraints, estimation | https://github.com/gboehl/pydsge |
| `DSGE.jl/` | **Julia** | NY Fed DSGE model (Smets-Wouters variant). Needs Julia 1.6-1.9 | https://github.com/FRBNY-DSGE/DSGE.jl |
| `DSGE_mod/` | **Dynare/MATLAB** | Smets-Wouters 2007, Gali 2010, Ascari-Sbordone, many more | https://github.com/JohannesPfeifer/DSGE_mod |
| `MMB/` | **Dynare/Octave** | MMB GUI (Electron app + 153+ models) | https://www.macromodelbase.com/ |
| `mmb-rep/` | **Dynare/MATLAB** | MMB replication files — 153+ .mod files with documentation | https://www.macromodelbase.com/ |

### Heterogeneous Agent
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `HARK/` | Python (pip: econ-ark) | ConsIndShock, ConsAggShock, Portfolio, Market, lifecycle | https://github.com/econ-ark/HARK |
| `sequence-jacobian/` | Python (NumPy/SciPy/Numba) | SSJ framework: Krusell-Smith, HANK, RBC examples | https://github.com/shade-econ/sequence-jacobian |
| `RA_HetAgents/` | Python | Representative agent and heterogeneous agent models | https://github.com/nikolakou/RA_HetAgents |

### Agent-Based
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `abce/` | Python | abcEconomics: production, trade, consumption ABM framework | https://github.com/AB-CE/abce |
| `BeforeIT.jl/` | **Julia** | Banca d'Italia ABM: multi-sector, multi-country | https://github.com/bancaditalia/BeforeIT.jl |
| `computational-economy/` | **Java** | Agent-based computational economics framework | https://github.com/uwol/computational-economy |

### Input-Output
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `iopy/` | Python | Leontief and Ghosh models, OECD I-O data support | https://github.com/WWakker/iopy |

### Overlapping Generations
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `OG-Core/` | Python | PSL overlapping generations core model (Tax Policy) | https://github.com/PSLmodels/OG-Core |

### General Frameworks
| Project | Language | Contents | Upstream |
|---------|----------|----------|----------|
| `Six_lectures_on_sfc_models/` | R/Python | Six lectures on SFC models (Passarella) | https://github.com/marcoverpas/Six_lectures_on_sfc_models |
| `DIY-Macro-sim-website/` | R/Quarto | 15+ classic macro models (Kaldor, Hicks, Lewis, etc.) | https://github.com/DIY-Macro-Sim/DIY-Macro-sim-website |

## Runtime Notes

- **Python** — the projects listed above are pip-installable and were last
  exercised on Python 3.13. Install them individually from their upstream
  sources; none is required by this repository.
- **Julia** — `DSGE.jl` pins older Julia releases and does not resolve on the
  newest versions. If you need to run it rather than read it, install a
  supported Julia via [juliaup](https://github.com/JuliaLang/juliaup) and then
  `Pkg.add("DSGE")`. See `JULIA_DSGE_GUIDE.md`.
- **Dynare / Octave** — the `.mod` files in `DSGE_mod` and the Macroeconomic
  Model Data Base need a Dynare install (bundled with Octave), available from
  [dynare.org](https://www.dynare.org/download/). Once installed, `addpath` to
  Dynare in Octave and run any `.mod` file.

## Quick Start Examples

### Run a HANK model (econpizza)
```python
import econpizza as ep
m = ep.load(ep.examples.dsge)
_ = m.solve_stst()
```

### Solve a consumption-savings model (HARK)
```python
from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType
agent = IndShockConsumerType()
agent.solve()
```

### Run a VAR (statsmodels)
```python
from statsmodels.tsa.api import VAR
import numpy as np
model = VAR(np.random.randn(100, 3))
results = model.fit(2)
```

### Build an SFC model (pysolve3)
```python
from pysolve3.model import Model
m = Model()
m.set_var_default(0)
m.var('Y', desc='GDP'); m.var('C', desc='Consumption')
m.param('G', default=20); m.param('alpha', default=0.6)
m.add('Y = C + G'); m.add('C = alpha * Y')
for _ in range(50): m.solve(iterations=100, threshold=1e-4)
```

### Sequence-Space Jacobian
```python
import sequence_jacobian as sj
# See the notebooks/ directory in the upstream repository:
# https://github.com/shade-econ/sequence-jacobian
```

## Mapping to MODEL_CATALOG.md

| Tradition | External Coverage | Primary Tool |
|-----------|------------------|--------------|
| SFC | Full (all 12 GL textbook models + Levy) | monetary-economics, pysolve3, sfc_models |
| DSGE | Good (NK, Smets-Wouters, financial frictions) | econpizza, gEconpy, DSGE_mod, mmb-rep |
| NK | Good (Taylor rule, Phillips curve, IS-LM) | econpizza, mmb-rep |
| RBC | Good (Kydland-Prescott, Hansen) | Quantitative-Macro-Models, econpizza |
| VAR | Full (Cholesky, BQ, BVAR) | statsmodels |
| Het. Agent | Excellent (HANK, Krusell-Smith, Aiyagari) | HARK, sequence-jacobian, econpizza |
| I-O | Basic (Leontief, Ghosh) | iopy |
| Kaleckian | Limited (some in mmb-rep) | mmb-rep |
| Sraffian | None — needs custom implementation | -- |
| ABM | Framework only (Mesa/ABCE) | abce |
