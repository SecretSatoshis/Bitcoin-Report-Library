# Bitcoin Report Library

The data engine behind [Secret Satoshis](https://secretsatoshis.com). Every day it pulls
Bitcoin on-chain and market data, US spot bitcoin ETF holdings and a set of annual reference
series, calculates the metrics and valuation models, checks the results, and publishes them as
open CSV files.

- **Browse the data:** [secretsatoshis.github.io/Bitcoin-Report-Library](https://secretsatoshis.github.io/Bitcoin-Report-Library/)
- **See it visualized:** [Market Dashboard](https://dashboard.secretsatoshis.com) and [Chart Library](https://charts.secretsatoshis.com)

## What it produces

A daily release of 30 files in `csv/`, listed with checksums in `release_manifest.json`:

| Group | Files |
|-------|-------|
| **Master data** | `master_metrics_data.csv.gz`: every metric, every day since 2010, plus weekly and monthly snapshots |
| **Report tables** | Summary, fundamentals, performance, 30/90/365-day correlation matrices, relative value and calendar rank changes, ROI, monthly returns, MTD/YTD comparisons |
| **Chart series** | Price models, price paths, drawdowns, cycle lows, halving eras and Bitcoin candles |
| **Outlook** | The annual Bear / Base / Bull price cases and dated support/resistance levels |
| **US spot bitcoin ETFs** | `etf_daily.csv` (each fund's bitcoin held, shares, NAV and flows by trading day), `etf_totals_daily.csv` (all funds, with cumulative flows and the flow-weighted entry price), `etf_quarterly.csv` (holdings and reported cost from each fund's SEC filings) |
| **Annual reference** | `annual_reference_data.csv`: U.S. median household income, world internet use and population, and estimated bitcoin owners, one row per series and year with its source |

The [release page](https://secretsatoshis.github.io/Bitcoin-Report-Library/) lists every
file with its date range, size and download link.

`price_outlook.csv` uses the report year for `outlook_year`. Each row carries the same
`outlook_status`. An `approved` release contains the year's Bear, Base and Bull targets
from `PRICE_OUTLOOK_CASES` in `data_definitions.py`. This does not imply an article is
published. A `pending` release contains only technical levels. Older releases without a
status require all three targets. The Agent 21 snapshot uses `outlook.status` and an
empty `outlook.cases` list while pending.

Each support and resistance level in `TECHNICAL_LEVELS` has a `start_date` for its historical event.
Weekly levels use the week's Monday and the $100,000 psychological level uses its first
crossing. Annual cases leave this field blank and span the chart. The dashboard draws dated
levels as solid lines with labels above their right end; the annual cases remain dashed.
The date locates the reference event without changing its editorial price to match a
different candle source. Older releases without dates retain their annual case lines.

Desktop dashboard legends switch from one to two columns when the series exceed the
available height beside the plot. Series run left to right across each row, then down, with
vertical scrolling only when both columns fill up. Bitcoin/current year stays first, followed
by Median and Average where present, then the remaining series ranked by their displayed value.
Hovering the chart updates this ranking to the selected date.

Performance tables export 7-, 30-, 90- and 365-calendar-day returns, cumulative 2- and
4-year returns, and WTD/MTD/YTD returns, in that order. The extra calculations are published
in the daily master data and weekly/monthly snapshots as well as `performance_table.csv`.
Year windows use the same calendar date (February 29 maps to February 28 when needed);
WTD starts from the prior Sunday's close, with MTD/YTD using the previous month/year close.
Prices carried over market holidays use the existing bounded fill. Missing history remains
unavailable. The dashboard separates trailing returns from calendar-period returns and
keeps asset names visible while scrolling the wider tables.

## How it works

```mermaid
flowchart LR
    subgraph Sources
        BRK["BRK<br/>on-chain data"]
        YF["Yahoo Finance<br/>market data"]
        CM["Coin Metrics<br/>miner efficiency"]
        AN["FRED · World Bank<br/>annual series"]
        ETF["ETF issuers · SEC<br/>fund holdings"]
    end

    subgraph Pipeline
        direction LR
        F["Fetch"] --> Q["Quality<br/>checks"] --> M["Metrics &<br/>models"] --> T["Report<br/>tables"]
    end

    R[("Daily release<br/>csv/")]

    subgraph Consumers
        D["Market Dashboard"]
        C["Chart Library"]
        N["Newsletter"]
        S["Investment Strategy"]
    end

    BRK & YF & CM & AN & ETF --> F
    T --> R
    R --> D & C & N & S
```

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SecretSatoshis/Bitcoin-Report-Library.git
cd Bitcoin-Report-Library
uv sync --locked
```

Run the tests:

```bash
uv run --no-sync python -m unittest discover -s tests -t .
```

Build a fresh release from the live sources, then check it:

```bash
uv run --no-sync python main.py
uv run --no-sync python validate_outputs.py
```

`main.py` fetches live data and rewrites `csv/`.

## Project layout

| Path | What's there |
|------|--------------|
| `main.py` | Runs the pipeline end to end |
| `sources.py` | Fetches and merges the daily data sources |
| `annual_data.py` | Fetches the annual reference series |
| `etf/` | Reads each spot bitcoin ETF's published data and SEC filings, and builds the ETF tables |
| `previous_release.py` | Reads files from the last published release |
| `freshness.py` | Decides whether a run is fit to publish |
| `metrics.py`, `cycles.py` | Metrics, valuation models and cycle series |
| `report_tables.py` | The published tables |
| `candle_data.py` | Daily, weekly and monthly candles |
| `data_definitions.py` | Configuration: tickers, series, reference data |
| `validate_outputs.py` | Release checks run before publishing |
| `release_manifest.py` | Writes `release_manifest.json`: the report date and each file's hash and size |
| `publication.py`, `data_validation.py` | Number precision for every published file, and shared date and candle checks |
| `build_release_page.py`, `templates/` | The release page, its sitemap and structured data |
| `agent21_examples.py` | The figures behind two example answers on the Agent 21 site |
| `dashboard/` | The Market Dashboard, a static site built from the release |
| `tests/` | One test file per module |

## Dashboard

`dashboard/` turns each release into the [Market Dashboard](https://dashboard.secretsatoshis.com),
a static site. The Chart Library renderer draws its three interactive charts. You need Node 24.

```bash
cd dashboard
npx --yes npm@12.0.2 ci
npm run sync:local
npm run dev
```

`npm run build` writes the site, its sitemap and its `llms.txt` guide to `dashboard/build/`.
`npm test` and `npm run test:browser` check it.

The relative valuation table shows how each asset's market-cap rank has moved over 7, 30,
90 or 365 days, from `relative_value_rank_changes.csv`, defaulting to 7 Day. Each comparison
uses the exact close that many calendar days before the report date. A 365-day window is
always 365 days, including across leap years. The export also retains daily, WTD, QTD and
YTD comparisons for existing consumers. That file has one row
per asset and period, with the baseline date, both ranks, the change and whether either rank
was missing.

## Data sources

The [BRK v0.13 migration audit](docs/brk-v0.13-migration.md) records the October 30,
2026 upstream breaking changes, verified source links, renamed/removed series,
reconstructed cohorts, current Puell and inflation definitions, and compatibility tests.

| Source | What | Terms |
|--------|------|-------|
| [BRK](https://bitview.space) | On-chain series and daily candles | BRK's terms |
| [Yahoo Finance](https://finance.yahoo.com) | Stock, ETF, index, futures and dollar-index closes; share counts | Yahoo's terms |
| [Coin Metrics Labs](https://labs.coinmetrics.io) | Monthly network efficiency (J/GH) | Coin Metrics' terms |
| [FRED](https://fred.stlouisfed.org/series/MEHOINUSA646N) / U.S. Census Bureau | U.S. median household income | U.S. government work, delivered under FRED's terms |
| [World Bank](https://data.worldbank.org) | World internet users (% of population) and population | CC BY 4.0 |
| [Our World in Data](https://ourworldindata.org/grapher/number-of-internet-users) | World internet users, 1990–2004, kept by hand | CC BY 4.0 |
| [Crypto.com](https://crypto.com/research) | Yearly estimates of bitcoin owners, kept by hand with each report linked | Crypto.com's terms |
| US spot bitcoin ETF issuers and [SEC EDGAR](https://www.sec.gov/edgar/search/) | Each fund's daily holdings, shares and NAV, collected from 2026-09-30, and its 10-Q and 10-K quarter ends | Each issuer's terms; SEC filings are public |
| [The Commoner Bitcoin ETF Tracker by TFTC](https://www.tftc.io/bitcoin-etf-flows/) | Supplemental fund flows. Data provided by [SoSoValue](https://sosovalue.com/assets/etf/us-btc-spot), with older issuer history compiled by [Farside Investors](https://farside.co.uk/bitcoin-etf-flow-all-data/). | [TFTC's source notice](https://www.tftc.io/bitcoin-etf-flows/data.json) limits CC BY 4.0 to TFTC's own work. Underlying provider terms apply. |

A fetched annual series that fails to download reuses its rows from the previous release,
which keep their original `retrieved_date`. A series that changes its format, or falls more
than three years behind, stops the release.

### How to read the US spot Bitcoin ETF data

A flow measures creations less redemptions. It excludes secondary-market trading volume.
A change in dollar assets also includes price moves. A change in bitcoin held can include
fees, trust transfers and reconciliation adjustments. Neither change alone proves investor demand.

- **Universe and dates.** Use NYSE sessions, including early closes, starting January 11, 2024.
  The original ten funds are joined by the Grayscale Mini Trust (BTC) on July 31, 2024
  and Morgan Stanley (MSBT) on April 8, 2026. Keep ARKB as the stable key for 21Shares
  (now TBIT). The August 2026 change of index and December ticker change are separate events.
  A settlement-dated share count moves back one exchange session, even when an issuer misses a file.
  IBIT and EZBC publish holdings and shares on different bases.
- **Fund flows.** For adjacent observed share counts, adjust yesterday's shares for a split,
  subtract that amount from today's shares, and multiply the difference by today's NAV for
  dollars or today's BTC per share for coins. Where shares are inferred from rounded NAV and
  assets, a basket count is used only when unique. Balances based on shares use a smoothed
  NAV/index ratio or the Grayscale fee schedule and are calibrated to actual observations.
  Before direct collection, some histories were reconstructed using SEC balances.
  A change to a fitted balance belongs in `other_change_btc`, outside net flows.
- **Gaps.** `btc_source` identifies the balance. `flow_source` separately identifies
  `shares`, `holdings`, `estimated`, `provisional` or `unavailable`. An observed balance
  can have an unknown or provisional flow. Secondary trade-date data can fill an issuer
  gap and the first session after it. Missing flows stay blank. Provisional and modeled
  observations can change when new source data arrives.
- **Daily totals.** Each session lists `expected_funds`, `flow_funds`, and `flow_status`.
  A single unknown fund flow suppresses both totals. A real zero is included. Status is
  `provisional` when any flow uses secondary data, otherwise `estimated` when any uses a
  model or balance change, otherwise `complete`. Unavailable coverage is `incomplete`.
  Cumulative flows and entry price are blank on incomplete dates and resume across
  available sessions. Check `incomplete_sessions` before claiming an uninterrupted total.
  Each fund's `market_share_pct` is its share of BTC held. Sum dollars and BTC separately.
- **Entry price.** `flow_weighted_entry_price` models a pool starting with no inherited
  coins. Daily net creations add BTC and dollars to the pool. Net redemptions remove
  coins and their proportional cost at the prior average, capped at the modeled balance.
  It estimates average net creation cost and cannot establish investor purchase prices.
- **SEC filings.** Use `quarter_end` for the accounting date and `trade_date` for the
  last trading session on or before it. Reported coin quantities use tagged facts or
  the fund's dated filing text. `fair value / price` marks an estimate. Each reported
  balance has its own implied accounting price. The ALL row includes only funds with
  costs, counted in `funds_with_cost`. It divides covered cost by covered BTC.
  The difference from the trade-date series is disclosed as `daily_vs_sec_pct`.
- **Monitoring.** Check [collector health](https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/etf_health.json)
  alongside the [release manifest](https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/release_manifest.json).
  The GitHub run summary lists source age and coverage. `flow_checks` compares non-secondary
  rows with the supplemental feed and flags absolute differences over $2 million.
  That feed can share issuers with the model, so agreement alone cannot validate a row.
  The collector can reuse a verified prior release on failure. Check `status` and
  `data_through` before treating a file as fresh.

Only a complete set of verified ETF recovery files can be promoted. A stale reuse must
carry the explicit `reused` status and matching cutoff. Both full and late runs compare
dated observations and filing cache keys to the previous release before replacing it.
The manifest lists recent exchange sessions for independent freshness checks.

### Collecting late ETF disclosures

All times below are UTC. The report covers the previous UTC date.
Only US trading sessions receive a row, including early closes.

| When | Trigger | Work |
|---|---|---|
| Daily 00:25 | cron-job.org | Dispatch the full market release on main |
| Daily 00:30 | GitHub Actions | Scheduled full market release |
| Tue–Sat 02:30 | cron-job.org | Dispatch `main.yml` on main with `etf_only` set to true |
| Tue–Sat 03:15 | GitHub Actions | Back up the evening check and catch late revisions |
| Tue–Sat 08:15 | GitHub Actions | Recheck overnight issuer files |
| Tue–Sat 10:30 | GitHub Actions | Recheck the morning TFTC feed |

The 02:30 and 10:30 checks follow [TFTC's two scheduled
updates](https://www.tftc.io/bitcoin-etf-flows/methodology) by 30 minutes.
The 03:15 check runs even if the external dispatch succeeded. An unchanged
ETF collection skips publication. All ETF retries require the matching
market release. A successful scheduler request means GitHub accepted the
dispatch. Verify the resulting workflow and its coverage summary separately.
Actual start and publication times depend on provider availability and GitHub's queue.

Use the daily fund row and its `flow_source` to check where a value came from.
When the issuer evidence is insufficient, match the fund and trade date to
`perEtfUsd` from [The Commoner Bitcoin ETF Tracker by TFTC](https://www.tftc.io/bitcoin-etf-flows/).
Data provided by SoSoValue for recent dates. Earlier history includes Farside.
The collector never splits an aggregate between missing funds. A fresh number
can replace a provisional figure during the provider's 30-day revision window.
If the feed goes down, a verified provisional value remains usable for the
same fund and session only. A missing value keeps the session incomplete.
Both daily flow totals stay blank until all expected funds have amounts.
A reported zero counts. A late position can correct holdings independently.
If a history download rolls over to a shorter window, preserve the verified
earlier sessions. Never calculate a creation by comparing nonadjacent files.

Where both 4pm series are missing, a previously verified same-session benchmark,
TFTC reference price or same-date BRK UTC close can support the valuation.
`price_basis` identifies temporary prices. Monitor `supplemental` in
[collection health](https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/etf_health.json)
for the latest session's incoming, used, retained and missing funds and
estimated prices. The retry summary compares against the preceding release.
Retries preserve non-ETF files and model parameters, and skip publication
when there is no material revision. For a manual retry, select **Recheck
ETF data** in Update Bitcoin Reports.

The [disclosure archive](https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/etf_disclosures.csv)
retains dated inputs even when a fund publishes only some fields. Use
`flow_basis` for additional detail on the daily calculation.

- **CoinShares BRRR.** Use the change between adjacent trade-date share counts.
  When four-decimal NAV reproduces net assets within ten cents and agrees with
  the displayed two-decimal NAV within half a cent, use that precision.
  The [prospectus](https://www.sec.gov/Archives/edgar/data/1841175/000199937125009896/bitcoin-424b3_072525.htm)
  distinguishes the redemption order from settlement. The November 16, 2026
  redemption of 200,000 shares is included once, on its issuer date.
- **Invesco BTCO.** The [portfolio](https://dng-api.invesco.com/cache/v1/accounts/en_US/shareclasses/46091J101/holdings/fund?idType=cusip&productType=ETF)
  identifies physical BTC separately from other assets. Multiply the change in
  settled shares from T to the next US session by T's NAV. When available, use
  the matching next-session quantity for those shares. Keep the original
  publication in the snapshot file. Until settlement, the balance is the latest
  observation and the day's flow is provisional or unavailable. When the
  share count changes before the matching BTC file arrives, the new balance
  is estimated until the quantity is published.
- **Morgan Stanley MSBT.** The [issuer's Eaton Vance site](https://www.eatonvance.com/products/etfs/digital-assets/morgan-stanley-bitcoin-trust.html)
  provides trade-date holdings and separately dated USD pricing, shares and assets.
  Missing or stale pricing cannot supply a confirmed creation or redemption.
- **WisdomTree BTCW.** Use [issuer inflows](https://www.wisdomtree.com/-/media/us-media-files/xls/irwebsite_inflows.xlsx)
  and [assets](https://www.wisdomtree.com/-/media/us-media-files/xls/irwebsite_aum.xlsx)
  in millions, reconciled against the US division totals. Add the signed
  trade-date flow to pre-settlement assets once. Recover NAV from those
  pre-settlement assets and the prior share count. Check changes against
  5,000-share baskets and SEC share counts. Between reported BTC balances,
  estimate BTC per share with the [annual 0.25% fee](https://www.sec.gov/Archives/edgar/data/1850391/000121465926014148/wtb11726110q.htm).
  The dollar flow is issuer-reported, while BTC conversion remains estimated.
  Health reports the last disclosure and last observed position separately.

### Comparing daily estimates with reported capital

For CoinShares BRRR and Fidelity FBTC, the [capital checks](https://secretsatoshis.github.io/Bitcoin-Report-Library/csv/etf_health.json)
compare each complete trading quarter with the trust's creations less redemptions.
In `etf_quarterly.csv`, `filed_net_usd` is `issued_usd` less `redeemed_usd`.
Use it for accounting totals. Both legs must belong to the same filing and period.
Q4 uses the annual figures less nine months. Conflicting Fidelity Q1 pairs
require corroboration from a single filing's six months less its second quarter.

For public-market comparisons, `comparable_net_usd` excludes `exempt_net_usd`.
This removes seed transactions for [CoinShares](https://www.sec.gov/Archives/edgar/data/1841175/000199937125003309/brrr_10k-123124.htm)
and [Fidelity](https://www.sec.gov/Archives/edgar/data/1852317/000095017025039452/ck0001852317-20241231.htm),
and Fidelity's December 6, 2024 exchange of 1,453,476 shares for $129,377,662 in
bitcoin from another fund. Financial statements can be rounded to thousands.
`daily_minus_comparable_usd` is the daily sum less this adjusted amount.
The ALL cost row has no capital figures. Differences over $2 million and
opposite signs trigger review. BRRR's daily sums and filed capital have
opposite signs in 2024 Q4, 2025 Q3 and 2026 Q2. Use the filings for those quarters.
Gross monthly redemptions alone cannot establish individual net trading days.

Replacing a fitted history requires complete dated secondary flows, two filed
balance anchors, no observed share counts, a gap over $2 million and more than
a 50% reduction in both the dollar gap and the unexplained BTC change.
CoinShares also requires a gap over 10% of gross capital transactions.
Fidelity requires the same improvement after allowing for the sponsor fee,
and excludes seed, private-transfer and fee-waiver periods. Replacements remain
provisional. Original endpoints are preserved and residuals stay outside flows.

## Reading the data

Every file can be read straight from its published URL:

```python
import pandas as pd
base = "https://secretsatoshis.github.io/Bitcoin-Report-Library/csv"
master = pd.read_csv(f"{base}/master_metrics_data.csv.gz", index_col="date",
                     parse_dates=True, low_memory=False)
annual = pd.read_csv(f"{base}/annual_reference_data.csv")
income = annual[annual.series == "us_median_household_income_usd"].set_index("year")["value"]
```

Daily flows (`*_sum_24h`, such as miner revenue, fees and transfer volume) are UTC
calendar-day totals: the difference between consecutive days of BRK's running totals, which
are published alongside them as `*_cumulative`. Each block counts on exactly one day, unlike
BRK's own `*_sum_24h` series, which are rolling 24-hour windows.

## Daily schedule

GitHub Actions runs the pipeline daily, scheduled for 00:30 UTC. Each run tests the code,
builds and validates the release, and commits it to `csv/`, which GitHub Pages serves. The
dashboard rebuilds from that commit, and once Pages serves the release the run asks the Chart
Library to rebuild.

## License

[GPL-3.0](LICENSE). The data comes from third-party sources and keeps their terms. The
bundled chart renderer and fonts in `dashboard/static/shared-chart/assets/` keep their own
licenses.


### Release identity and data corrections

The calendar `release_id` is unchanged. Use `revision` to identify the published data,
including same-day ETF corrections. It hashes the schema version, report date, sorted
filename and digest pairs, and model parameters. The separate `generated_at` timestamp
distinguishes rebuilds with identical content. Older manifests can omit the revision.
The publisher checks the tested Git base before pushing, then verifies that Pages and
the chart build serve this generation, including the HTML hash of the cumulative ETF chart.

New cycle-low exports carry the original close in `observation_date`. Each next observed
low starts a new cycle. This removes duplicate closes in January 2015 and December 2018
and includes November 20, 2022. Relative valuations now show stock coverage and the last
observed close date. Missing stock history leaves the corresponding values blank.
Dashboard rank arrows compare the same assets on both dates. The absolute rank uses all
assets with current data. Miner models include input date and age. The manifest includes
paired return counts for correlation windows, with zero when history is ineligible.
