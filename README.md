# Stochastic Models with Applications

University project on stochastic processes, Monte Carlo methods, and financial applications.

The notebooks present the experiments. Reusable simulation and pricing functions live in `src/stochastic_models/`, with unit tests in `tests/`.

## Notebooks

| Notebook | Topic | Status |
| --- | --- | --- |
| `01_poisson_process.ipynb` | Poisson process simulation and validation | Implemented |
| `02_brownian_motion.ipynb` | Brownian motion and random walks | Implemented |
| `03_geometric_brownian_motion.ipynb` | Geometric Brownian motion methods | Implemented |
| `04_european_call.ipynb` | European call pricing and Black-Scholes comparison | Implemented |
| `05_barrier_options.ipynb` | Continuous and discrete up-and-out barriers | Implemented |
| `06_discrete_barrier_options.ipynb` | Discrete barrier monitoring and sensitivity | Implemented |
| `06_jump_diffusion.ipynb` | Merton jump-diffusion | Implemented |
| `07_snowball_options.ipynb` | Optional snowball option case study | Starter template |
| `08_prediction_markets.ipynb` | Prediction markets and the December 2026 Fed decision | Implemented; requires local archival data |

Notebooks 04, 05 and 06 use the bundled Amazon closing-price data in `notebooks/data/`. Notebook 08 verifies its archival inputs against the SHA-256 hashes in [`docs/task8/DATA_SOURCES.md`](docs/task8/DATA_SOURCES.md). The required files belong under `data/task8/raw/`; the raw archive is kept locally and ignored by Git; processed data is also ignored. See the data notes for source details and the optional Atlanta Fed workbook.

## Setup

Python 3.11 or newer is required. From the repository root, create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install the project dependencies and register a Jupyter kernel:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m ipykernel install --user --name stochastic-models --display-name "Python (Stochastic Models)"
```

Start JupyterLab with the environment activated:

```bash
jupyter lab
```

Select **Python (Stochastic Models)** and run notebooks from top to bottom. Notebook outputs are written beneath `results/` and are excluded from Git. The optional Atlanta Fed panel in Notebook 08 uses `openpyxl`, which is installed with the project requirements.

## Tests

Run the unit test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

## Repository layout

```text
notebooks/                  Experiments and explanations
notebooks/data/             Bundled Amazon closing prices
src/stochastic_models/      Shared stochastic simulation and pricing code
tests/                      Unit tests
data/task8/raw/             Local Task 8 source data (ignored)
docs/task8/DATA_SOURCES.md  Task 8 data provenance and setup
results/                    Generated notebook figures and tables (ignored)
```
