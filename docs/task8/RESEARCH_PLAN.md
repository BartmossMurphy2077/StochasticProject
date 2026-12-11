# Task 8B · Prediction Markets and Monetary Policy Expectations

**Research question.** What did Kalshi prices imply about the December 9, 2026
Federal Reserve decision, how did those expectations change, and can a
comparable futures-implied distribution be measured on the same clock?

The course's optional Task 8B asks for a quantitative case study motivated by
a weekly podcast. In the June 6 *Odd Lots* episode, Susquehanna's Jeremy Maletz
describes its market-making business, liquidity provision and the potential
for prediction markets to reveal information about economic outcomes. Daily
transaction volume and stale prices matter for interpreting a policy forecast.
This case study investigates the information in prices for a specific Fed
meeting. [Bloomberg episode](https://omny.fm/shows/odd-lots/why-susquehanna-is-building-a-prediction-markets-business) · [Timestamped transcript, around 05:24 and 08:22](https://podscripts.co/podcasts/odd-lots/why-susquehanna-is-building-a-prediction-markets-business)

## Scope for the December 14 presentation

Center the study on the market-implied distribution published by the
EconFutures research team. Chart the daily estimates for the December meeting,
then use a frozen pre-release row to illustrate exactly how the stochastic
model works. Once the decision is published, evaluate that frozen distribution
against the official outcome. Use CME as a numerical comparator if comparable
observations are available. Use Atlanta Fed as a methodological comparison
with one separately labeled SOFR example. [Data availability and snapshot](DATA_SOURCES.md)

| Experiment | Phase 2 scope and feasibility |
| --- | --- |
| 1. Prediction market expectations | Ready. Plot daily cut, hold and hike masses, expected midpoint, standard deviation and Shannon entropy on the observed support. Use the 37 completed UTC trade dates from October 29 to December 4 as the initial single-meeting sample. Add new vintages separately. |
| 2. Kalshi and CME FedWatch | Conditional on a usable export and matching timestamps and FOMC outcomes. Compare signed and absolute mass differences, mean absolute differences and total variation. Compare midpoint mean and standard deviation where the level distribution is complete and the tail treatment is comparable. Use a methodological comparison if the snapshots cannot be matched. |
| 3. Exact versus Monte Carlo | Ready after approval. Simulate 100,000 outcomes from the frozen row, compare exact and simulated mean, variance, standard deviation and easing, tightening and tail masses. |
| 4. Monte Carlo convergence | Ready after approval. Use 100, 1,000, 10,000 and 100,000 draws and multiple reproducible replicates. Plot error or RMSE with standard error and a reference slope of −1/2. |
| 5. Multi-meeting scenarios | Ready as an illustrative extension. Reuse the December change distribution for a short IID example. Show the mean path, percentile band and exact versus simulated terminal distribution. Any further changes are hypothetical scenarios. |
| 6. Forecast evaluation | December evaluation awaits the announcement. Calculate the probability assigned to the actual outcome, Brier and log scores. If historical as-of snapshots and official outcomes can be matched, add a descriptive comparison at fixed horizons. |
| 7. Atlanta Fed | Published historical workbook verified. Compare instrument design and report the mean, interquartile range and distribution shape for one specified three-month SOFR window. Use a binned approximation only when the published support is adequate and disclose the treatment of tails. |

The Amazon interest-rate sensitivity extension can follow the presentation if
needed. Its historical valuation inputs and Task 4–6 notebooks are outside this
case study.

## Meeting clock and fixed information set

The scheduled statement is **December 9 at 19:00 UTC**, 14:00 EST or 03:00 in
Shanghai on December 10. The pre-meeting target range is 3.75%–4.00%, midpoint
3.875%. Freeze the **December 4 UTC trading-date row**, downloaded on
December 6, as the primary prospective forecast. It contains the latest
complete day available in the captured publisher vintage. Any optional later
update remains separate. For that update, set a cutoff of **December 9 at
18:00 UTC** (13:00 EST and 02:00 in Shanghai on December 10). With daily-only
data, the December 8 UTC trade date is the last eligible day and the file must
also be obtained before the cutoff to count as a prospective refresh.
[December FOMC schedule](https://www.federalreserve.gov/newsevents/2026-December.htm) · [Previous statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm)

Record the event, native date, UTC interval, retrieval time and file hash.
The last trade can differ by strike, and the date indicates a daily
information window. For CME, record the actual quote time or documented
settlement valuation time. Require a common documented as-of convention and
availability by the cutoff for a formal comparison. Same-date observations
with different clocks can be discussed with the time difference stated.
Use the post-release statement for the policy outcome and the FRED bounds
for the effective-date cross-check. Historical recovery after a meeting
is retrospective even when the input trades occurred before that meeting.

## Mathematical specification

Work in basis points for changes. Use the federal funds target-range midpoint
for the rate. For a 25 bp wide target range, an EconFutures bin labeled
`a` percent corresponds to upper bound `a + 0.25` percent and midpoint
`a + 0.125` percent. With a baseline of 3.875%, labels 3.50, 3.75 and 4.00
therefore map to −25, 0 and +25 bp. Keep the full published support for moments.
The lowest and highest modeled bins may contain tail mass allocated to
representative outcomes by the source. Report effects of alternative
representative values if those bins carry material mass. For headline
direction and scoring, use outcome bins fixed before the release
(large cut, 25 bp cut, hold, 25 bp hike, large hike), with large meaning
a magnitude greater than 25 bp. A realized move outside the published numeric
support still maps to its appropriate direction and large-move category.

Validate that each row's reported masses are finite, nonnegative and add to
100% within numerical tolerance. Divide by 100 to get probabilities. Record
blank columns as outside the publisher's available support and keep explicit
zeros distinct. The publisher already constructs and normalizes a distribution
from threshold contracts. Should direct event-contract data become available
with permission, keep bid, ask and trade prices and timestamps separately.
Normalize across mutually exclusive and exhaustive outcomes only after
checking that every required quote is present and usable. Disclose raw sums,
spreads, staleness and any fallback to last trades. A book midpoint is an
estimate of price under market frictions and risk premia.

For a single increment with masses `p_i` at changes `x_i`, use
`mu = sum(p_i * x_i)` and `variance = sum(p_i * (x_i - mu)^2)`.
Use `-sum(p_i * log(p_i))` over positive masses for entropy, in nats.
For IID increments, `r_n = r_0 + X_1 + ... + X_n`,
`E[r_n] = r_0 + n * mu` and `Var(r_n) = n * variance`.
Convolve sparse integer-bp increment distributions to obtain the exact
terminal probabilities. Later-meeting marginal target distributions carry
information about all intervening meetings, so a transition model would
need independent justification. Keep scenarios short and their assumptions
explicit.

Use NumPy's generator with seed 42 as the reproducible default. The 95%
interval around an MC mean uses `s / sqrt(N)` as its estimated standard error.
Use independent replicates to assess the variance estimator and rare-bin
uncertainty. The sampled distribution and the MC standard error describe
different kinds of uncertainty. More draws improve simulation precision at
fixed inputs. Market frictions, model assumptions and the forecasting horizon
still affect the empirical estimates.

For matched distributions with the same outcomes, compute
`TV(p, q) = 0.5 * sum(abs(p_i - q_i))`. For the realized category `y`,
report `p_y`, Brier score `sum((p_i - 1{i=y})^2)` and log loss `-log(p_y)`.
A zero assigned to a realized category yields infinite log loss. Any smoothing
sensitivity needs a rule fixed before outcome verification. A single meeting
shows how the scoring works. Calibration requires repeated forecasts on
comparable horizons, with dependence and small sample size considered.

## Proposed notebook and presentation

Create `notebooks/08_prediction_markets.ipynb` after scope approval. Use
`src/stochastic_models/` for reusable mathematics and align outputs with
`results/figures/task08/` and `results/tables/task08/`. Keep API credentials
out of Git and keep the notebook reproducible from the preserved inputs.

1. Research question, podcast and three market instruments.
2. Data provenance, observation windows and frozen distribution.
3. Daily Kalshi distributions and uncertainty measures.
4. Categorical rate changes, exact moments and Monte Carlo convergence.
5. Short hypothetical multi-meeting scenarios and exact convolution.
6. CME comparison when available and separate Atlanta Fed context.
7. Evaluation after release, limitations and references.

**Slide 1** introduces the podcast question, the December meeting and the
categorical rate-change model. **Slide 2** uses the cut/hold/hike time series,
one exact-versus-Monte-Carlo or outcome-scoring result, and the principal data
limitation. Backup figures can include the terminal distribution, convergence
curve and separate SOFR distribution. Prepare to explain why a futures price
needs a model to yield meeting probabilities, why a wide spread weakens a
market-implied estimate, and what a single Brier score tells us.
