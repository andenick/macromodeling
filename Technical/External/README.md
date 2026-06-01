# External Model Implementations

External open-source macroeconomic model repos downloaded to `Inputs/External_Code/`. These are read-only reference implementations — do not modify originals.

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

## Cloned Repos (Inputs/External_Code/)

### SFC Tradition
| Repo | Language | Contents |
|------|----------|----------|
| `monetary-economics/` | Python (IPython notebooks) | Complete Godley-Lavoie Ch 3-10: SIM, SIMEX, PC, LP, REG, OPEN, BMW, BMWK, DIS, DISINF, INSOUT |
| `SFC_models/` | Python (pip: sfc_models) | Alternative SFC framework, algorithmic equation generation |
| `pysolve3/` | Python (pip: pysolve3) | SFC equation solver, iterative convergence |
| `Godley_Lavoie_Python_Codes/` | Python (Jupyter notebooks) | Additional GL model implementations |

### DSGE / New Keynesian
| Repo | Language | Contents |
|------|----------|----------|
| `econpizza/` | Python (JAX) | Nonlinear DSGE, HANK (1-asset, 2-asset), examples in YAML |
| `gEconpy/` | Python (PyMC) | DSGE toolkit with auto FOC derivation, .GCN model files |
| `pydsge/` | Python (PyMC) | DSGE with occasionally binding constraints, estimation |
| `DSGE.jl/` | **Julia** | NY Fed DSGE model (Smets-Wouters variant). Needs Julia 1.6-1.9 |
| `DSGE_mod/` | **Dynare/MATLAB** | Smets-Wouters 2007, Gali 2010, Ascari-Sbordone, many more |
| `MMB/` | **Dynare/Octave** | MMB GUI (Electron app + 153+ models) |
| `mmb-rep/` | **Dynare/MATLAB** | MMB replication files — 153+ .mod files with documentation |

### Heterogeneous Agent
| Repo | Language | Contents |
|------|----------|----------|
| `HARK/` | Python (pip: econ-ark) | ConsIndShock, ConsAggShock, Portfolio, Market, lifecycle |
| `sequence-jacobian/` | Python (NumPy/SciPy/Numba) | SSJ framework: Krusell-Smith, HANK, RBC examples |

### RBC / Neoclassical Growth
| Repo | Language | Contents |
|------|----------|----------|
| `Quantitative-Macro-Models/` | Python + MATLAB | RBC, Aiyagari, Krusell-Smith, neoclassical growth |

### Heterogeneous Agent (new)
| Repo | Language | Contents |
|------|----------|----------|
| `RA_HetAgents/` | Python | Representative agent and heterogeneous agent models |

### Agent-Based
| Repo | Language | Contents |
|------|----------|----------|
| `abce/` | Python | abcEconomics: production, trade, consumption ABM framework |
| `BeforeIT.jl/` | **Julia** | Banca d'Italia ABM: multi-sector, multi-country |
| `computational-economy/` | **Java** | Agent-based computational economics framework |

### Input-Output
| Repo | Language | Contents |
|------|----------|----------|
| `iopy/` | Python | Leontief and Ghosh models, OECD I-O data support |

### Overlapping Generations
| Repo | Language | Contents |
|------|----------|----------|
| `OG-Core/` | Python | PSL overlapping generations core model (Tax Policy) |

### General Frameworks
| Repo | Language | Contents |
|------|----------|----------|
| `Framework/` | Python | General economic modelling framework |
| `Six_lectures_on_sfc_models/` | R/Python | Verps SFC model lectures |
| `DIY-Macro-sim-website/` | R/Quarto | 15+ classic macro models (Kaldor, Hicks, Lewis, etc.) |

## Runtime Requirements

### Python (all working)
- Python 3.13.7 in a virtual environment
- All 11 packages verified working

### Julia (partially working)
- Julia 1.12.6 installed via winget
- DSGE.jl requires Julia 1.6-1.9 (dependency conflict with 1.12)
- **To fix**: Install Julia 1.10 LTS via juliaup, then `Pkg.add("DSGE")`
- Cloned source code in `DSGE.jl/` is fully readable as reference

### Dynare/Octave (needs manual install)
- Dynare 7.0 installer at `Inputs/External_Code/dynare-7.0-win.exe` (92 MB)
- Run installer (needs admin/UAC), installs Octave bundled
- Then: open Octave, `addpath` to Dynare, run any .mod file from `DSGE_mod/` or `mmb-rep/`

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
# See notebooks in Inputs/External_Code/sequence-jacobian/notebooks/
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
