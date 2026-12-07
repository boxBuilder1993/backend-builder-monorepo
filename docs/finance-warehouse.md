# Finance warehouse

Status on 2026-12-07: **the catalog, the data dictionary and the first three notebooks are built**
(step 1 of section 8). The quality checks, the model tables and the study notebooks are still a
plan; each section says which is which.

The finance app collects market data every night and trains models on it. This document describes
the layer an analyst works in: one catalog to query, written standards for the data, checks that
keep it honest, and marimo notebooks to look at it and work in it.

The columns of every `core` table are in [finance-warehouse-schema.md](finance-warehouse-schema.md).

## 1. The pieces

| Piece | What it is | Where it lives | State |
|---|---|---|---|
| Catalog | One DuckDB file over the store, with the Postgres scores attached | `~/.local/share/finance/warehouse/catalog.duckdb` on the desktop | built |
| Helpers | `finance.analytics`: build the catalog, connect to it, look around | `apps/finance/src/finance/analytics/` | built |
| Data dictionary | Every table and column: meaning, unit, when it is null | `columns.toml` in the package, loaded into `marts.columns` | built |
| Standards | Naming, units, price policy, research rules (section 5) | this document | written |
| Notebooks | Interactive marimo notebooks, served from the desktop | `apps/finance/notebooks/` | three built |
| Quality checks | Freshness, gaps, jumps; run after each nightly sync | a reaction in the finance app | planned |

The catalog stores no source data. Deleting it loses nothing: it is rebuilt from the store in
about 80 seconds.

## 2. The data as it is today

Checked on the desktop on 2026-12-07.

### 2.1 Where it is

- **Store.** The Hugging Face dataset `shr22avan/finance-data` is the durable copy. The desktop
  mirror at `~/.local/share/finance/mirror/shr22avan--finance-data/` is the working copy. Every file
  written is recorded in the Postgres table `data_file` with its checksum and publish time; on
  2026-12-07 no file was waiting to be published.
- **Two layers in the store.** `raw/` holds each source file as downloaded. `parquet/` holds the
  typed tables built from them, one file per dataset per day, in `year=YYYY/` folders.
- **Postgres** (`finance` database, in the `backend-builder-monorepo-postgres-1` container) holds
  the file ledger, every model, fit, walk-forward and search with its scores, and the runtime's run
  history. It is the only copy of the scores.

### 2.2 The tables

Row counts and dates are from the mirror on 2026-12-07.

| Table | One row is | Source | Coverage | Rows |
|---|---|---|---|---|
| `equity` | one NSE security, one series, one trading day | NSE cash-market bhavcopy | 2021-09-01 → 2026-12-04, 1,305 days | 2.87 M (EQ and BE series) |
| `equity_1m` | one symbol, one minute | Zerodha Kite | 2023-10-03 → 2026-11-08, 770 days | 161 M |
| `index` | one NSE index, one day | NSE index archive | 2021-09-01 → 2026-12-04 | 157 K (169 indices a day) |
| `commodity` | one MCX futures contract, one day | MCX bhavcopy | 2021-09-01 → 2026-12-04, 1,357 days | 149 K |
| `us_equity` | one US symbol, one day | Yahoo | 1962-01-02 → 2026-12-04 | 26.3 M |
| `us_listings` | one US symbol on one snapshot day | Nasdaq Trader | 2026-09-26 → today | 651 K |

Reference tables, each one file, replaced when the source changes:

| Table | Contents | Rows |
|---|---|---|
| `securities` | ISIN → stable security id (`sid`), first and last date seen, last symbol | 7,263 ISINs, 6,916 securities |
| `corp_actions` | NSE corporate actions since 2021 with a parsed kind and, for splits and bonuses, a price factor | 14,094 |
| `symbol_changes` | old symbol → new symbol with the change date | 1,090 |
| `equity_master` | NSE's list of listed equities: company, listing date, face value | 2,651 |
| `index_constituents` | members of 13 NSE indices with NSE's industry label, per snapshot | 10,829 |
| `holidays` | NSE holidays per market segment | 251 (2026 only) |
| `kite_instruments` | Kite's instrument list: token, symbol, segment, lot size | 10,430 |
| `us_symbols`, `us_sectors` | US symbols, and sector, industry, country, size bucket | 13,666 / 171,515 |

Model outputs, also in the store: `walkforward` (predictions of every walk-forward, 29 GB),
`inference` (per-run outputs, 42 GB), `backtests`, `screens`, `studies`.

### 2.3 Things an analyst must know

These are the facts that make a naive query wrong.

1. **`equity` prices are as traded, not adjusted.** A 1:5 split shows as an 80% fall. The view
   `equity_adj` adds `adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_volume`, adjusted for
   splits, bonuses and consolidations. Dividends are **not** adjusted for, so returns are price
   returns, not total returns.
2. **Symbols change; `sid` does not.** A company that renames, or whose ISIN changes on a
   face-value split, keeps one `sid`. Join and group by `sid`, display `symbol`.
3. **The bhavcopy has 48 series.** On 2026-12-04: EQ 2,787 rows, SM (SME) 374, BE (trade-for-trade)
   176, plus bonds, government securities and others. The `equity` view keeps EQ and BE only.
4. **Units differ by table.** `equity.turnover` is in rupees. `index.turnover_cr` is in crore
   rupees. `commodity.value_lakh` is in lakh rupees. `deliv_pct` is a percentage, 0–100.
5. **`equity_1m` is a chosen universe, not the market.** About 600 symbols: Nifty 500 members,
   anything trading over ₹25 crore a day, three ETFs, and 22 indices (which have no volume). It is
   unadjusted, in IST with no time zone attached, and each bar is stamped at its start: the 09:15
   bar covers 09:15:00–09:15:59 and the last bar of a day is 15:29.
6. **`equity_1m` stops on 2026-11-08.** The Kite login expires daily and has not been renewed.
7. **Industry labels are today's.** `index_constituents` snapshots start on 2026-10-24. Applying
   them to earlier years assumes a stock's industry and index membership never changed, and leaves
   out stocks that were delisted before then.
8. **`commodity` has every expiry.** One commodity has several rows a day. `commodity_continuous`
   picks the nearest contract at least 5 days from expiry.
9. **`us_equity.adj_close` is adjusted for splits and dividends** by Yahoo; the other US price
   columns are not.
10. **`index` and `equity_1m` name indices differently.** `Nifty 50` in the daily table, `NIFTY 50`
    in the minute table.

### 2.4 Known problems

- **Scanning a whole daily table can fail.** Each table is 1,300 or more small files and the
  desktop's open-file limit is 1,024; a full scan of `equity` failed with "Too many open files"
  during this survey.
- **The disk is 86% full** (47 GB free of 342 GB). Model outputs take 71 GB.
- **The holiday table covers 2026 only**, so earlier gaps cannot be told from holidays by lookup.
  The trading calendar has to come from the days that have data.
- **Analysis scripts sit outside the repo.** The first-hour and Friday studies are loose files in
  `~/momentum/` on the desktop.
- **ETF unit splits are not adjusted.** NSE's corporate-action file does not list them, so the
  adjusted prices of ETFs still show the split as a fall: SETFGOLD is down 99% on 2022-01-06.
  There are 148 one-day adjusted moves over 50%, across 133 securities, mostly ETFs. Until this
  is fixed, leave ETFs out of return studies or filter those days.
- **A renamed symbol's minute history is stored twice**, once under each name (ICICIPRULI and
  ICICILIFE, SETFGOLD and SBIGOLD). `core.minute_bars` keeps one copy; `raw.equity_1m` has both.
- **A symbol can belong to more than one security.** NSE reuses the symbols of delisted
  securities: 3,362 securities have 3,356 distinct latest symbols.
- **`raw.securities.n_days` counts every series** (block deals, T+0), so it can exceed the number
  of trading days. `core.securities.n_days` counts EQ and BE days only.

## 3. The catalog

One DuckDB file with three schemas. An analyst reads `core` and `marts`; `raw` is there to trace a
number back to its source. The Postgres database is attached read-only as `app`, so models, fits
and walk-forward scores can be joined to market data in one query.

### 3.1 `raw`: the store, unchanged

Views straight over the Parquet mirror, one per table in section 2.2, under the store's own names
(`raw.equity`, `raw.equity_1m`, `raw.securities`, …). One name differs: the store's `index` table
is `raw.index_daily`, because `index` is a reserved word in SQL.

### 3.2 `core`: analysis-ready

Thirteen tables. The columns of each are in the
[schema document](finance-warehouse-schema.md) and in `marts.columns`.

| Table | One row is | Rows |
|---|---|---|
| `core.securities` | one NSE security | 3,362 |
| `core.trading_days` | one NSE trading day | 1,306 |
| `core.daily_prices` | one security, one day; traded and adjusted prices | 2.88 M |
| `core.daily_returns` | one security, one day; close-to-close, overnight and intraday returns | 2.88 M |
| `core.minute_bars` | one security, one minute | 154 M |
| `core.corporate_actions` | one corporate action | 14,094 |
| `core.indices` | one NSE index, with its name in each source | 175 |
| `core.index_daily` | one index, one day | 158 K |
| `core.index_minute_bars` | one index, one minute | 6.6 M |
| `core.index_members` | one security in one index on one snapshot | 12,330 |
| `core.commodity_daily` | one MCX commodity, one day; the continuous contract | 31 K |
| `core.us_securities` | one US symbol, with sector and size bucket | 13,628 |
| `core.us_daily_prices` | one US symbol, one day | 26.3 M |

### 3.3 `marts`: built for a question

Built today:

| Table | Purpose |
|---|---|
| `marts.tables` | one row per table: what a row is, source, key, row count, first and last date |
| `marts.columns` | the data dictionary: table, column, type, unit, when it is null, meaning |
| `marts.build` | when the catalog was built and from which mirror |

Planned:

| Table | Purpose |
|---|---|
| `marts.data_health` | one row per check per run: dataset, check, status, detail (section 6) |
| `marts.intraday_grid` | one row per symbol per day: open, and price at each 15-minute mark |
| `marts.walk_forwards`, `marts.horizon_scores` | the Postgres model tables flattened: one row per walk-forward per horizon with its scores |

### 3.4 How it is built

Each `core` table is one SQL file in `apps/finance/src/finance/analytics/sql/core/`, numbered in
build order. A header in the file gives its key, whether it is split by year, and which raw
tables it needs. A build:

1. creates the `raw` views over the mirror;
2. runs each SQL file and writes the result as Parquet (one file per year for the large tables),
   so nothing reads the 1,300 small daily files at query time;
3. checks each table: every column must be in the dictionary and every dictionary column must
   exist, and the key must have no nulls and no duplicates;
4. writes the `marts` tables;
5. points `catalog.duckdb` at the new build in one step.

If any step fails, the build is thrown away and the previous catalog stays in place. Open
notebooks keep reading the build they opened. The last two builds are kept on disk (2.5 GB each).
A table whose raw data is missing is skipped, not failed.

**Not wired yet:** the catalog is rebuilt by hand (`make warehouse APP=finance`). Rebuilding it
after each nightly sync comes with the quality checks.

## 4. Working with it

On the desktop, from the repo:

| Command | What it does |
|---|---|
| `make warehouse APP=finance` | build the catalog from the mirror |
| `make notebooks APP=finance` | serve the notebooks now and at boot (unit `bb-notebooks@finance`) |
| `uv run python -m finance.analytics tables` | list the tables of the current catalog |

The notebooks are on port 9410 of the desktop, bound to localhost; the password is the admin token
in `~/.config/backend-builder/finance.env`. From the Mac:

```
ssh -f -N -L 9410:localhost:9410 shravan@shravan1993-himalayas.nord
```

then open `http://localhost:9410`.

In a notebook or a Python session:

```python
from finance import analytics

con = analytics.connect()               # read-only; Postgres attached as `app`
analytics.tables(con)                   # every table: row meaning, key, rows, dates
analytics.describe(con, "core.daily_returns")   # its columns, from the dictionary
analytics.sample(con, "core.daily_returns")     # ten rows
con.sql("select ... from core.daily_prices where ...").pl()   # any query, as a polars frame
```

In marimo, a SQL cell with `engine=con` runs DuckDB SQL against the catalog directly.

**Adding a table or a column.** Add or edit the SQL file, add the column to `columns.toml`, run
the tests, rebuild. A column missing from the dictionary fails the build.

## 5. Standards

### 5.1 Names

- Tables and columns are `snake_case`. A table name says what one row is, in the plural
  (`daily_prices`, `minute_bars`).
- `date` is a trading day. `ts` is a timestamp in IST, stamped at the start of its bar.
- An index is identified by `index_key`, its name in upper case (`NIFTY 50`), in every table.
- `sid` is the stable security id and the join key. `symbol` is for display.
- A price column says which price it is: `close` is as traded, `adj_close` is adjusted.
- A return column says its span: `ret_cc` (close to close), `ret_overnight`, `ret_intraday`.

### 5.2 Units

- Prices in rupees (US tables in dollars). Volume in shares. Turnover in rupees in `core`,
  whatever the source used.
- Returns are natural-log returns, stored as fractions. Basis points and percentages are for
  display only.
- A column whose unit is not its table's default carries the unit in its name (`turnover_cr`).

### 5.3 Prices

- Signals and returns use adjusted prices. Simulated trades and costs use traded prices.
- Returns are price returns. Any figure that includes dividends says so.

### 5.4 Every table

- Has a declared key, checked for duplicates and nulls.
- Has an entry in `marts.columns` for every column. A table with an undocumented column fails the
  build.
- States its coverage and its refresh time.

### 5.5 Research

- A study is a notebook or script committed to the repo. It states its period, its universe and
  its price policy at the top.
- A study reads `core` and `marts`, never the mirror's files directly.
- A reported number can be regenerated by running the committed file against the store.
- A result that tests many cuts says how many were tested.

## 6. Quality checks

Planned. The key and dictionary checks of section 3.4 already run in every build.

One reaction, run by the nightly sync after the store is updated. It writes one row per check to
`marts.data_health`. A failing check does not stop the sync; it shows on the health notebook.

| Check | Fails when |
|---|---|
| Freshness | a dataset's last day is older than the last trading day by more than its allowance |
| Missing days | a trading day has equity data but no index or commodity data, or the reverse |
| Row counts | a day's row count differs from the 20-day median by more than 20% |
| Keys | a declared key has duplicates or nulls |
| Price sanity | high < low, a price ≤ 0, or close outside the day's range |
| Adjustment | an adjusted close moves more than 40% in a day with no corporate action recorded |
| Minute coverage | a symbol in the Kite universe has fewer than 300 bars on a full session |
| Reference | a traded ISIN has no `sid`; an index member has no industry |
| Publication | a file in the ledger is older than a day and not published |

## 7. Notebooks

Marimo notebooks are plain Python files, so they are reviewed and versioned like the rest of the
code. They live in `apps/finance/notebooks/` and read only the catalog.

| Notebook | What it shows | State |
|---|---|---|
| `dictionary.py` | pick a table: what a row is, its columns from `marts.columns`, coverage and a sample | built |
| `explorer.py` | pick a security: daily prices, returns, minute bars of one day, corporate actions | built |
| `sql.py` | the catalog connected, with a few starter queries, for free work | built |
| `health.py` | freshness per dataset, the check results, recent sync runs, Kite login state, disk space | planned |
| `models.py` | per-horizon scores, deciles and calibration for any walk-forward | planned |
| `studies/first_hour.py`, `studies/weekend.py` | the two studies, rebuilt on `core` | planned |

**Serving.** The systemd user unit `bb-notebooks@finance` runs `marimo edit` on the notebooks
folder, bound to `127.0.0.1`, with the admin token as password, and a 10 GB memory cap so a query
cannot starve the worker. It is reached from the Mac through an SSH tunnel (section 4).

**Editing.** Edit mode changes the files in the desktop's checkout. Anything under
`notebooks/scratch/` is ignored by git and is the place for throwaway work. A change to a tracked
notebook shows up as a modified file in that checkout and reaches `main` through a pull request.
Still open: whether to serve from a separate checkout so that the deployed one stays clean.

**Safety.** The catalog connection is read-only, and the Postgres attachment is read-only, so a
notebook cannot change the store or the scores.

## 8. Order of work

1. **Catalog and dictionary. Done.** `raw` and `core`, `marts.columns`, a command to rebuild the
   catalog, tests. Marimo installed; `dictionary.py`, `explorer.py` and `sql.py`.
2. **Health.** The checks reaction, `marts.data_health`, `health.py`, and the rebuild after each
   nightly sync.
3. **Models.** The model marts and `models.py`.
4. **Studies.** The two studies moved onto `core` and committed.

## 9. Open questions

1. **Disk.** At 47 GB free, the catalog (2.5 GB a build, two kept) fits, but the model outputs
   keep growing. Old walk-forward and inference files could be dropped from the desktop mirror and kept
   only on Hugging Face.
2. **History before 2021-09.** The bhavcopy archive goes back further. Extending it is a separate
   backfill.
3. **Point-in-time industry and index membership.** Snapshots only accumulate from 2026-10-24.
   Earlier history would need another source.
4. **Desktop stability.** The desktop booted eight times between 2026-11-30 and 2026-12-07, three
   of them after a crash. The notebooks are unavailable whenever it is down.
5. **Dividends.** Total-return series need dividend amounts parsed from `corp_actions`, which today
   only carries factors for splits and bonuses.
6. **ETF unit splits.** They need a source, or a rule that infers them from the price and the
   fund's announcements, before ETF returns can be trusted (section 2.4).
