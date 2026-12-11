# Task 8B · Data Sources and Availability

Checked on December 6, 2026. The [research plan](RESEARCH_PLAN.md) uses
Kalshi-derived distributions for the main empirical study.

| Source | Availability verified | Use in the study |
| --- | --- | --- |
| Kalshi direct | Public anonymous market-data endpoints are documented. Direct research archival and sharing are restricted by the Developer Agreement. | Document settlement and market structure. Use the public research release for probabilities. |
| EconFutures | CSV downloaded and validated. 7,199 rows across 46 contract preambles, July 2, 2021–December 4, 2026. `KXFED-26DEC` has 176 distinct UTC observation dates. | Primary source. Freeze the last row from this vintage and preserve source bytes locally. |
| CME FedWatch | Guide documents a one-year lookback and Excel downloads for a selected meeting. A usable December export and matching quote timestamps were not verified. A separate subscription API offers end-of-day and intraday feeds and longer history. | Data-dependent comparison. Cite its methodology even if usable probabilities remain unavailable. |
| Atlanta Fed Market Probability Tracker | Historical workbook downloaded. `DATA` contains 328,902 rows spanning 927 observation dates, March 29, 2023–December 3, 2026. | Separate description and sample distribution for quarterly SOFR. Raw option prices were unavailable in the workbook. |
| Federal Reserve and FRED | Official meeting calendar and October decision verified. Both target-range CSVs downloaded for January 1, 2024–December 5, 2026, with 1,070 observations each. | Verify baseline and effective dates. Use official policy statements to label realized decisions, including holds. |

## Kalshi contracts and the research release

Kalshi lists five direction-and-size contracts for the December meeting under
`KXFEDDECISION-26DEC`. The separate `KXFED-26DEC` event in the `KXFED` series
uses threshold contracts that ask if the **upper bound** of the post-meeting target range exceeds
each specified strike. The EconFutures file derives its distribution from the
threshold contracts. Adjacent threshold prices yield a mass for the interval
between them. Separate yes contracts can produce midpoint values that sum to
more or less than one, and the threshold prices themselves describe overlapping
events. [Event series](https://kalshi.com/markets/kxfeddecision/fed-meeting/kxfeddecision-26dec) · [Threshold rules](https://kalshi.com/markets/kxfed/fed-funds-rate/kxfed-26dec) · [Federal Reserve working paper, section 3](https://www.federalreserve.gov/econres/feds/files/2026010pap.pdf)

The read-only Kalshi API documents discovery using event and market endpoints
and chart intervals of 1, 60 and 1,440 minutes. Candlesticks expose bid, ask,
trade price, volume, open interest and the UTC period endpoint. Older settled
markets use a dedicated historical tier. The published Developer Agreement
restricts research use of the direct API, including collection and storage,
and requires written permission for sharing. An initial accessibility probe
was discarded without opening or using the response after the restriction was
confirmed. Kalshi's research program offers a route for authorized data
requests if direct bid-ask or trade-level analysis becomes necessary.
[Public market-data docs](https://docs.kalshi.com/getting_started/quick_start_market_data) · [Candlesticks](https://docs.kalshi.com/api-reference/market/get-market-candlesticks) · [Historical data](https://docs.kalshi.com/getting_started/historical_data) · [Developer Agreement](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf) · [Research program](https://news.kalshi.com/p/kalshi-launches-research-arm-prediction-markets)

The EconFutures authors publish daily Kalshi-implied distributions and invite
research use with citation. The published method uses the last trade per
threshold per UTC day, carries prices forward when needed, adjusts the
threshold curve for monotonicity, and differences and normalizes the adjusted
prices. Extreme-bin construction and movement of some tail mass are part of
the publisher's estimation. `volume` counts contracts across strikes in the
event. A positive daily total can coexist with stale strikes. Bid-ask spreads,
trade recency per strike, market depth and fees cannot be reconstructed from
this distribution table alone. An estimated zero can result from these
processing choices. We retain the research CSV locally and cite the authors
because broad dataset redistribution rights were not established.
[EconFutures downloads](https://econfutures.com/) · [Authors' replication package](https://github.com/jdkatz21/Prediction_Markets_Public) · [Fed-level driver and 12.5 bp moment adjustment](https://github.com/jdkatz21/Prediction_Markets_Public/blob/main/code/convert_trades_to_pdfs/data_convert_runner.R#L5-L13) · [Distribution implementation](https://github.com/jdkatz21/Prediction_Markets_Public/blob/main/code/convert_trades_to_pdfs/convert_trade_level_data_cdfs.R)

## Frozen primary forecast and provenance

- **Event and row.** Contract `KXFED-26DEC`, `date=2026-12-04`. It is the
  last completed UTC trade day in the downloaded vintage. The day ends at
  December 5 00:00 UTC (December 4 19:00 EST and December 5 08:00 Shanghai).
- **Freeze time.** Download finished on **December 6 12:06:10 UTC**
  (07:06:10 EST and 20:06:10 Shanghai). The publisher file's HTTP
  Last-Modified was December 5 17:16:13 UTC.
- **Forecast check.** The row assigns about **97.96%** to a 25 bp hike,
  **1.02%** to holding the rate and **1.02%** to a 50 bp hike under the
  publisher's bin mapping. Other listed bins had zero estimated mass. These
  are pre-release market-implied estimates as preserved on December 6.
- **Local source file.** `data/task8/raw/2026-12-06/econfutures_fed_levels.csv`
  is an unchanged 1,354,483-byte copy. SHA-256
  `1703b4d636d205bd93bff26b981afa73a1d24cb95a6f594ed6295253ca01a20a`.
  [Download from the study authors](https://kalshi-and-the-rise-of-macro-markets.s3.amazonaws.com/daily_distribution_data/wide/daily_distributions_fed_levels.csv)
- **Reading a vintage.** The CSV URL updates over time. A file downloaded
  later can be suitable for retrospective analysis. Use the recorded hash
  to identify this particular prospective vintage. Preserve later downloads
  under separate names and record their own observation and retrieval times.

## Traditional derivatives and outcomes

**CME FedWatch.** Thirty-day federal funds futures quote 100 minus the
implied monthly average effective federal funds rate (EFFR). CME uses
day weights, the current or implied EFFR, an assumed relationship between
EFFR and target changes, and a 25 bp probability tree to produce target-range
probabilities. Convert the published ranges to the same change bins using
the 3.75%–4.00% baseline. A single futures price is a mean-like signal and
requires assumptions to obtain a full distribution. If the public export
is available through the embedded tool, record its permissions and time
convention before reuse. No historical CME probabilities were collected
in Phase 1. [FedWatch tool](https://www.cmegroup.com/markets/interest-rates/cme-fedwatch-tool) · [User guide](https://www.cmegroup.com/tools-information/quikstrike/cme-fedwatch-tool-user-guide.html) · [Methodology](https://www.cmegroup.com/articles/2023/understanding-the-cme-group-fedwatch-tool-methodology.html) · [Subscription API](https://www.cmegroup.com/market-data/market-data-api/fedwatch-api.html)

**Atlanta Fed.** The tracker infers risk-neutral distributions for the
three-month compounded SOFR referenced by quarterly CME SOFR futures
options. The estimation note describes discounted option payoff expectations
over 80 beta-transformed normal basis densities, with nonnegative mixture
weights summing to one and a Dirichlet-based prior. The workbook has
observation dates, quarterly reference windows, bins, means, modes and
quartiles. It has no direct standard-deviation field. Reference-window
probabilities describe average SOFR, including the SOFR–EFFR spread and
multiple possible policy decisions in that window. Mapping to one meeting
would require modeling those features. The workbook permits personal and
educational use. The source file is kept locally with SHA-256
`34db22c22a6db3071230c5ddbb2a50b5c122eb642dfaf87d292a3ee3aa976e0e`.
[Tracker](https://www.atlantafed.org/en/research-and-data/data/market-probability-tracker) · [Historical workbook](https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/market-probability-tracker/mpt_histdata.xlsx) · [Simplex regression](https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/market-probability-tracker/market-probability-tracker_simplex-regression.pdf) · [Estimation specifics](https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/market-probability-tracker/market-probability-tracker_estimation-specifics.pdf)

**Fed statements and FRED.** The official October 28 statement maintained
3.75%–4.00%. FRED shows the same effective bounds on December 5. Both source
series are public domain with citation requested. The saved range CSVs end
before the forecast cutoff. For the December decision, record the range from
the official statement and check the later effective date separately. Stable
daily bounds do not identify which dates were FOMC decisions.
[Meeting calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Previous statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm) · [FRED lower bound](https://fred.stlouisfed.org/series/DFEDTARL) · [FRED upper bound](https://fred.stlouisfed.org/series/DFEDTARU)

## Running the Task 8B notebook

From the repository root, follow the README's environment and kernel steps.
The notebook verifies the exact archival inputs before using them. These are
the required files under `data/task8/raw/2026-12-06/`.

| File | SHA-256 |
| --- | --- |
| `econfutures_fed_levels.csv` | `1703b4d636d205bd93bff26b981afa73a1d24cb95a6f594ed6295253ca01a20a` |
| `DFEDTARL.csv` | `1c3e96e5fc2b415842ce8bf0ed80472c3d567539d328f72a78e8fac1efd78652` |
| `DFEDTARU.csv` | `cb219dace53b7f06411f57086eae3fb09402939a838f0d6d1b6dac1339ec5c12` |

Use the December 6 archive on the original checkout. A collaborator with
permitted access to the same archive can place those exact files in the listed
folder and check the hashes. The live URL has since updated. For the optional
quarterly SOFR exhibit, also preserve `atlanta_mpt_histdata.xlsx` in the same
folder and install `openpyxl` in the project environment with
`python -m pip install 'openpyxl>=3.1,<4'`. The notebook will display a notice
if that exhibit's inputs are absent. The generated results are local under
`results/tables/task08/` and `results/figures/task08/`.

## December decision and historical scores

On December 9, 2026 at 19:00 UTC the Fed announced a 25 bp increase to
4.00%–4.25%, effective December 10. The announcement supplies the realized
outcome for the frozen forecast. A separate FRED check at 05:52 UTC on
December 11 still returned December 9 as the latest observation, so the
implementation note supplies the effective date. The original forecast
archive was retained. The three historical meetings use dated pre-release
input rows matched to official statements. [December statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm) · [Implementation note](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a1.htm) · [FOMC calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)

A follow-up attempt at the CME meeting export redirected to a login and
returned an error. A quantitative CME comparison still requires a matching
and usable data export.
