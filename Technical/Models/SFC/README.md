# SFC Models

Stock-Flow Consistent model implementations.

## Godley-Lavoie Textbook Models (`godley_lavoie/`)

Implementations from Godley & Lavoie (2007, 2012) *Monetary Economics*.

**Implemented:**
- `model_sim.py` -- Model SIM: Simplest model (Chapter 3)
- `model_pc.py` -- Model PC: Portfolio choice with bonds (Chapter 4)
- `model_lp.py` -- Model LP: Liquidity preference, long bonds (Chapter 5)

**Planned** (9 remaining):
SIMEX, REG, OPEN, BMW, BMWK, DIS, DISINF, GROWTH, INSOUT

**Support:**
- `calibration/calibrate_model_pc.py` -- US data calibration for Model PC
- `tests/verify_model_*.py` -- Replication verification scripts

All models inherit from `SFCModel` in `Technical/shared/framework/sfc_model.py`.

## Levy Institute Models (`levy_institute/`)

Planned implementations of Levy Economics Institute Strategic Analysis models.

## Dependencies

Models import from `Technical/shared/`:
- `framework/sfc_model.py` -- SFCModel base class
- `framework/solver.py` -- Gauss-Seidel solver
- `framework/accounting.py` -- Balance sheet and transaction flow matrices
- `data_loaders/` -- ALFRED, Z.1 data loaders
- `visualization/` -- Model plotting utilities
