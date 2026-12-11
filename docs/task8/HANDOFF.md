# Task 8B · Phase 1 Handoff

**Christian and Codex · December 6, 2026**

- **Active branch** `feature/task8-prediction-markets`
- **Base** `origin/main` at `fb9d74e`. The fetched remote had no shared
  integration branch. Task 8 uses no Amazon or other topic-branch dependency.
- **Latest milestone** `Document Task 8B research plan and freeze forecast provenance`.
  Run `git log -1 --format='%h %s'` to identify the exact commit.
- **Tracked files** `docs/task8/RESEARCH_PLAN.md`, `docs/task8/DATA_SOURCES.md`,
  `docs/task8/HANDOFF.md` and `data/task8/.gitignore`.
- **Local capture** `data/task8/raw/2026-12-06/` contains the research
  distribution CSV, its HTTP response headers, the Atlanta workbook and
  the two FRED target-bound CSVs. Keep the directory intact when changing
  branches. Git tracks this handoff and the provenance, and ignores the raw
  and processed data folders.
- **Research completed** Official assignment and podcast reviewed. Official
  data sources investigated. A fixed prospective December 4 forecast was
  captured on December 6. CME's export and its data clock remain unverified.
- **Independent checks** A data reviewer verified the Kalshi research
  publication, December data and API restrictions. A monetary policy reviewer
  verified the Fed calendar, FRED downloads, CME methodology and Atlanta
  workbook. A mathematical reviewer checked threshold mapping, convolution,
  convergence and the forecast evaluation design.

## Verification

- The frozen research CSV has 7,199 rows. The 176 December dates are unique,
  with finite, nonnegative masses summing to 100% within numerical tolerance.
  A separate download produced the same SHA-256 hash.
- The two FRED files each cover 1,070 contiguous daily dates through December
  5. The latest lower and upper values agree with the October Fed statement.
- Atlanta data coverage, workbook fields and reuse notice were inspected.
  Model tests and numerical experiments follow approval of the research plan.

## Next session

1. Confirm approval for the primary EconFutures scope and any permitted CME
   comparison. The written plan defines the input selection and forecast
   cutoff.
2. Implement the data reader and monetary-policy model, then
   `notebooks/08_prediction_markets.ipynb` and targeted tests. Verify file
   hashes, timestamp ordering, probability mass, score edge cases, and exact
   convolution against small enumerated examples.
3. Keep the saved primary forecast frozen. If a later candidate is available
   before the December 9 18:00 UTC cutoff, save it separately. When the
   announcement appears at 19:00 UTC, label the policy decision from the Fed
   release and score the saved distribution.
4. Prepare two slides from verified results. Use a qualitative comparison for
   any source whose probability distribution or observation time remains
   unavailable.

## Notebook implementation · December 11, 2026

**Christian and Codex** on `feature/task8-prediction-markets`, based on
`origin/main` at `fb9d74e`. Latest milestone is
`Build Task 8B prediction markets notebook`. Use
`git log -1 --format='%h %s'` for the commit ID.

- Added [Notebook 08](../../notebooks/08_prediction_markets.ipynb), reusable
  policy-distribution calculations in `src/stochastic_models/monetary_policy.py`,
  and `tests/test_monetary_policy.py`. Updated the README, data provenance,
  and ignore rules for generated Task 8 outputs.
- The notebook checks archival hashes, plots 37 daily market-implied
  distributions, and compares a 100,000-draw simulation against exact
  moments. The convergence experiment estimates mean and variance errors.
  The four-meeting illustration compares exact convolution and simulated
  cumulative changes with independent increments.
- The frozen distribution assigned 97.9592% to the realized +25 bp hike.
  The official outcome raised the range to 4.00%–4.25%. Its Brier score is
  0.00062474 and log loss is 0.02061929. July, September, and October are
  evaluated retrospectively at one- and seven-day horizons.
- The Atlanta Fed workbook contains a separate quarterly SOFR comparison.
  A matched numerical CME comparison needs a usable official export and
  observation times. The live download attempt redirected to login and
  returned an error.
- Independent mathematical, policy and data checks were completed. Five
  unit tests passed. Run All passed with eight code cells and produced
  nine CSVs and four figures when the optional SOFR inputs were available.
  Figures and tables are generated under `results/figures/task08/` and
  `results/tables/task08/`. Data licensing and input paths are in the
  [data notes](DATA_SOURCES.md).

For the presentation, use the December expectation plot and the prospective
score. The convergence and convolution figures are available as backup.
