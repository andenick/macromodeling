# Julia DSGE Setup Guide

## Installation

These notes assume Julia 1.12.x installed via [juliaup](https://github.com/JuliaLang/juliaup) (or from julialang.org) and available as `julia` on your `PATH`. Substitute `<JULIA_INSTALL_DIR>` for your local install path where needed.

## Available Julia Packages

### MacroModelling.jl (recommended — works with Julia 1.12)
Modern DSGE toolkit by Thore Kockerols. Supports:
- Smets-Wouters 2003/2007
- RBC models
- 1st-3rd order perturbation
- Bayesian estimation (HMC/NUTS)

```julia
using MacroModelling

# Define a simple RBC model
@model RBC begin
    1/c[0] = β * (α * z[1] * k[0]^(α-1) + 1 - δ) / c[1]
    k[0] = (1-δ) * k[-1] + z[0] * k[-1]^α - c[0]
    z[0] = ρ * z[-1] + ε[x]
end

@parameters RBC begin
    α = 0.33
    β = 0.99
    δ = 0.025
    ρ = 0.95
end

get_steady_state(RBC)
get_irf(RBC)
```

Source repo: `Inputs/External_Code/MacroModelling.jl/`

### DSGE.jl (NY Fed — needs Julia 1.6-1.9)
The official NY Fed DSGE model. Incompatible with Julia 1.12 due to pinned dependencies.
To use: install Julia 1.10 LTS via juliaup, then `Pkg.add("DSGE")`.

Source repo: `Inputs/External_Code/DSGE.jl/`

## Running Julia
```bash
# Julia on PATH (recommended):
julia

# Or call the executable directly from your install:
# <JULIA_INSTALL_DIR>/bin/julia
```
