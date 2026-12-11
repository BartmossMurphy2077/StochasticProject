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

## Running Notebook 08

Notebook 08 reads three verified CSV files from `data/task8/raw/`. Download the current EconFutures release and the two FRED target-range series from the repository root. Windows PowerShell uses `curl.exe`; on macOS or Linux, use `curl`.

```powershell
New-Item -ItemType Directory -Force data/task8/raw | Out-Null
curl.exe -L "https://kalshi-and-the-rise-of-macro-markets.s3.amazonaws.com/daily_distribution_data/wide/daily_distributions_fed_levels.csv" -o data/task8/raw/econfutures_live.csv
curl.exe -L "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARL&cosd=2024-01-01&coed=2026-12-05" -o data/task8/raw/DFEDTARL.csv
curl.exe -L "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU&cosd=2024-01-01&coed=2026-12-05" -o data/task8/raw/DFEDTARU.csv
```

On macOS or Linux, use these equivalent commands:

```bash
mkdir -p data/task8/raw
curl -L "https://kalshi-and-the-rise-of-macro-markets.s3.amazonaws.com/daily_distribution_data/wide/daily_distributions_fed_levels.csv" -o data/task8/raw/econfutures_live.csv
curl -L "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARL&cosd=2024-01-01&coed=2026-12-05" -o data/task8/raw/DFEDTARL.csv
curl -L "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU&cosd=2024-01-01&coed=2026-12-05" -o data/task8/raw/DFEDTARU.csv
```

The EconFutures URL is updated over time. Notebook 08 uses the frozen December 4, 2026 snapshot, so filter later rows out of the downloaded release before running the notebook. Run this from the repository root:

```python
import csv
from hashlib import sha256
from pathlib import Path

folder = Path("data/task8/raw")
source = folder / "econfutures_live.csv"
target = folder / "econfutures_fed_levels.csv"
with source.open(encoding="utf-8-sig", newline="") as input_file:
    reader = csv.DictReader(input_file)
    columns = reader.fieldnames
    rows = [row for row in reader if row["date"] <= "2026-12-04"]
with target.open("w", encoding="utf-8", newline="") as output_file:
    writer = csv.DictWriter(output_file, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

expected = "1703b4d636d205bd93bff26b981afa73a1d24cb95a6f594ed6295253ca01a20a"
actual = sha256(target.read_bytes()).hexdigest()
if actual != expected:
    raise RuntimeError(f"EconFutures snapshot hash mismatch: {actual}")
print("Frozen EconFutures snapshot verified.")
```

The current release filters to the expected snapshot and hash. If EconFutures changes earlier rows, this check will stop; use the archived December 6 file documented in [`DATA_SOURCES.md`](docs/task8/DATA_SOURCES.md) instead. Notebook 08 also verifies both FRED hashes when it runs. Then install the dependencies using the setup above, start JupyterLab, and run `notebooks/08_prediction_markets.ipynb` with the **Python (Stochastic Models)** kernel.

The Atlanta Fed SOFR panel is optional. To include it, place the exact archived `atlanta_mpt_histdata.xlsx` file in `data/task8/raw/`; its expected hash and source notes are in [`DATA_SOURCES.md`](docs/task8/DATA_SOURCES.md). `openpyxl` is included in `requirements.txt`.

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
