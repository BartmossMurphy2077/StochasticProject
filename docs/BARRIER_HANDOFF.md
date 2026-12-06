# Amazon European and barrier option handoff

Christian and Codex · 6 December 2026 · `feature/amazon-barrier-study`

Notebook 04 prices the European call and checks path count, time steps, and
volatility. Notebook 05 prices the continuous and scheduled up-and-out calls and
runs the five comparison experiments. Each notebook can run independently with
the kernel described in the [README](../README.md). They use the bundled 2024
AMZN closes and the selected strike of 100 USD, calculated as 250 / 2.5.

- `src/stochastic_models/utils.py` loads and calibrates the shared case.
- `src/stochastic_models/options.py` evaluates discrete survival, conditional
  Brownian bridge weights, and the analytical continuous benchmark. GBM prices
  use the existing `gbm_from_brownian` function.
- `notebooks/04_european_call.ipynb` and `notebooks/05_barrier_options.ipynb`
  contain the methods, experiments, and interpretation. Run All generates tables
  and figures in `results/tables/` and `results/figures/`, in task-specific folders.
- `tests/test_barrier_options.py` checks calibration, knockout on touch,
  analytical agreement with numerical integration, grid coupling, and input
  validation. Run `python -m unittest discover -s tests -v` from the project root.

The seed-42 baseline gives a European Monte Carlo price of 122.18 USD against
122.37 USD from Black–Scholes. The continuous bridge estimate is 59.85 USD
against 59.89 USD analytically. The monthly and daily prices are 70.32 and
62.34 USD. The paired daily-minus-continuous gap is 2.50 USD, with a 95%
Monte Carlo interval of [2.40, 2.60] USD.

The schedules are evenly spaced in model time. The risk-free rate and barrier
are illustrative, and volatility is estimated from historical prices. The reported
intervals measure simulation uncertainty under the chosen model and inputs.

When combining branches, preserve the Task 3 helpers alongside `amazon_call_case`
in `utils.py` and preserve the GBM functions used by both notebooks. Rerun the
notebooks and the combined test suite after integration.

Final verification on 6 December 2026 used a fresh Python environment. Both
notebooks ran end to end in separate Jupyter kernels, and all seven unit tests
passed. Notebook 04 generated four tables and three figures. Notebook 05
generated six tables and five figures.

## Standalone Task 6 notebook · 6 December 2026

Christian and Codex · `feature/amazon-barrier-study`

- Added `notebooks/06_discrete_barrier_options.ipynb` and listed it in the
  README. The jump-diffusion notebook belongs to Task 7.
- The new notebook uses the same Amazon calibration and pricing functions.
  It includes a missed-crossing example, nested schedules with shared exact
  GBM paths, a paired continuous comparison, daily barrier and volatility
  sweeps, and a daily sample-size experiment.
- Run All generates five tables under `results/tables/task06/` and four
  figures under `results/figures/task06/`. The joint study in Notebook 05
  retains the continuous grid refinement experiment.
- Tasks 5 and 6 share the existing pricing interface. Use Notebook 06 for
  the Task 6 presentation and Notebook 05 for the continuous barrier
  derivation and grid convergence.
- All seven existing unit tests passed. Run All passed in fresh Jupyter
  kernels from both the repository root and `notebooks/`. It reproduced the
  monthly price of 70.32 USD, daily price of 62.34 USD, and continuous bridge
  price of 59.85 USD. The paired daily premium was 2.50 USD.
- The case still uses evenly spaced dates in model time and illustrative
  contract parameters. The next integration check is to rerun the Task 6
  notebook when the shared Task 3 code is combined with the barrier branch.

## Notebook numbering · 6 December 2026

Christian and Codex · `feature/amazon-barrier-study`

The notebook filenames now follow assignment order. Task 7 is
`notebooks/07_jump_diffusion.ipynb`, and the optional snowball case is
`notebooks/08_snowball_options.ipynb`. Both files were renamed with their
contents preserved byte for byte. The README paths and notebook sequence were
verified against the eight files.

When integrating `feature/06-jump-diffusion`, carry the contributor's
implemented notebook into the Task 7 path and update its repository-root
lookup from `06_jump_diffusion.ipynb` to `07_jump_diffusion.ipynb`. Rerun that
notebook from the project root and from `notebooks/` after integration.
