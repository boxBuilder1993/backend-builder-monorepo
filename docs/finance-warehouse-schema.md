# Finance warehouse: `core` schema

Status: **built, 2026-12-07.** Companion to [finance-warehouse.md](finance-warehouse.md), which
explains the catalog, how it is built and the standards.

`core` is the schema an analyst queries. Each table is one SQL file in
`apps/finance/src/finance/analytics/sql/core/`. This document says what one row is, the key, and
every column. The same descriptions are in the catalog itself (`marts.tables`, `marts.columns`),
loaded from `columns.toml` next to the SQL; a build fails if a table and that file disagree.

## Conventions

- **Key.** The columns that identify one row. The build fails if a key has duplicates or nulls.
- **`sid`** is the stable id of an NSE security: the first ISIN it was seen under. It survives
  symbol changes and ISIN changes. Join on `sid`; show `symbol`.
- **`date`** is an NSE trading day (a US trading day in the US tables). **`ts`** is IST without a
  time zone, stamped at the start of the bar.
- **Prices** are in rupees (dollars in the US tables). A column without `adj_` is the price as
  traded. A column with `adj_` is adjusted for splits, bonuses and consolidations, and not for
  dividends.
- **Returns** are natural-log returns stored as fractions: 0.01 is about 1%.
- **Turnover** is in rupees in every `core` table.
- **Null** means "not known" or "does not apply", never zero. The Null column says when.
- **Every table is built**, not computed when queried: a build writes each one as Parquet, one
  file per year for the tables marked "by year" below.

## Tables

| Table | One row is | Key | Files | Rows on 2026-12-07 |
|---|---|---|---|---|
| [`securities`](#coresecurities) | one NSE security | `sid` | one | 3,362 |
| [`trading_days`](#coretrading_days) | one NSE trading day | `date` | one | 1,306 |
| [`daily_prices`](#coredaily_prices) | one security, one day | `sid`, `date` | by year | 2,877,811 |
| [`daily_returns`](#coredaily_returns) | one security, one day | `sid`, `date` | by year | 2,877,811 |
| [`minute_bars`](#coreminute_bars) | one security, one minute | `sid`, `ts` | by year | 154,177,948 |
| [`corporate_actions`](#corecorporate_actions) | one corporate action | none | one | 14,094 |
| [`indices`](#coreindices) | one NSE index | `index_key` | one | 175 |
| [`index_daily`](#coreindex_daily) | one index, one day | `index_key`, `date` | one | 157,642 |
| [`index_minute_bars`](#coreindex_minute_bars) | one index, one minute | `index_key`, `ts` | by year | 6,599,936 |
| [`index_members`](#coreindex_members) | one security in one index on one snapshot | `index_key`, `sid`, `as_of` | one | 12,330 |
| [`commodity_daily`](#corecommodity_daily) | one MCX commodity, one day | `symbol`, `date` | one | 31,121 |
| [`us_securities`](#coreus_securities) | one US symbol | `symbol` | one | 13,628 |
| [`us_daily_prices`](#coreus_daily_prices) | one US symbol, one day | `symbol`, `date` | by year | 26,329,341 |

---

## `core.securities`

One row per NSE security that has ever appeared in the EQ or BE series since 2021-09-01.
From `core.daily_prices`, `raw.equity_master`, `raw.index_constituents`, `raw.kite_instruments`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | text | no | Stable security id |
| `symbol` | text | no | Latest NSE symbol. Not unique: NSE reuses the symbols of delisted securities |
| `isin` | text | no | Latest ISIN |
| `company` | text | if not in NSE's current list | Company name |
| `series` | text | no | Series on its last traded day: `EQ` or `BE` |
| `listing_date` | date | if not in NSE's current list | NSE listing date |
| `face_value` | double | if not in NSE's current list | Current face value, rupees |
| `first_date` | date | no | First day in the store (not before 2021-09-01) |
| `last_date` | date | no | Last day in the store |
| `n_days` | bigint | no | Days traded in EQ or BE in the store |
| `is_active` | boolean | no | Traded on the latest trading day |
| `industry` | text | if not in Nifty Total Market | NSE industry label, latest snapshot |
| `indices` | text[] | no (may be empty) | Indices it belongs to, latest snapshot, as `index_key` |
| `has_minute_bars` | boolean | no | Has rows in `minute_bars` |
| `kite_token` | bigint | if not on Kite | Kite instrument token |

`industry` and `indices` are today's values. See `index_members` for the snapshots. To look a
security up by symbol, take the row with the latest `last_date`.

## `core.trading_days`

One row per day on which NSE cash-market data exists. Derived from the data, because the holiday
table covers 2026 only.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `date` | date | no | Trading day |
| `prev_date` | date | on the first day | Previous trading day |
| `next_date` | date | on the latest day | Next trading day |
| `day_of_week` | int | no | 1 = Monday … 7 = Sunday |
| `days_since_prev` | int | on the first day | Calendar days since `prev_date`: 1 midweek, 3 over a normal weekend |
| `is_week_start` | boolean | no | First trading day of its ISO week |
| `is_week_end` | boolean | no | Last trading day of its ISO week |
| `is_month_end` | boolean | no | Last trading day of its calendar month |
| `is_special_session` | boolean | no | A weekend session, or a session shorter than 300 minutes (Muhurat, a drill) |
| `session_minutes` | int | on days without minute bars | Minutes with a NIFTY 50 bar that day; 375 on a normal day |
| `n_securities` | int | no | EQ and BE securities traded |
| `n_minute_symbols` | int | no | Securities with minute bars; 0 when there are none |

`is_week_end` and `is_month_end` are false on the latest day until the next one arrives. Before
the minute bars start (2023-10-03) only weekend sessions can be detected as special.

## `core.daily_prices`

One row per security per day it traded, EQ and BE series only. From `raw.equity` joined to
`raw.securities`, with factors from `raw.corp_actions`. Same logic as the app's `equity_adj` view.

| Column | Type | Unit | Null | Meaning |
|---|---|---|---|---|
| `date` | date | | no | Trading day |
| `sid` | text | | no | Stable security id |
| `symbol` | text | | no | Symbol on that day |
| `isin` | text | | no | ISIN on that day |
| `series` | text | | no | `EQ` or `BE` |
| `open`, `high`, `low`, `close` | double | ₹ | no | Prices as traded. `close` is NSE's official close |
| `last` | double | ₹ | no | Last traded price |
| `prev_close` | double | ₹ | no | Previous close as NSE reported it |
| `avg_price` | double | ₹ | rarely, where NSE gives none | Volume-weighted average price of the day |
| `volume` | bigint | shares | no | Shares traded |
| `turnover` | double | ₹ | no | Value traded |
| `trades` | bigint | | no | Number of trades |
| `deliv_qty` | bigint | shares | about 10% of rows, where NSE gives none | Shares marked for delivery |
| `deliv_pct` | double | 0–100 | with `deliv_qty` | `deliv_qty` as a percentage of `volume` |
| `adj_factor` | double | | no | Multiplier from traded to adjusted price; 1.0 after the security's last action |
| `adj_open`, `adj_high`, `adj_low`, `adj_close` | double | ₹ | no | Traded price × `adj_factor` |
| `adj_volume` | bigint | shares | no | `volume` ÷ `adj_factor` |

- Adjusted prices are comparable across time for one security. The latest day's adjusted price
  equals its traded price.
- A new split or bonus changes `adj_factor` on every earlier row of that security. Adjusted
  columns are therefore not fixed history; traded columns are.
- A security has no row on a day it did not trade.
- `(sid, date)` is unique: no security has an EQ row and a BE row on one day.
- **ETF unit splits are not in NSE's corporate-action file, so they are not adjusted.** The
  adjusted prices of ETFs still show the split as a fall (SETFGOLD, 2022-01-06, −99%). There are
  148 one-day adjusted moves over 50% across 133 securities, mostly ETFs.

## `core.daily_returns`

One row per row of `daily_prices`. All returns come from adjusted prices.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `date` | date | no | Trading day |
| `sid` | text | no | Stable security id |
| `symbol` | text | no | Symbol on that day |
| `prev_traded_date` | date | on the security's first row | The security's previous traded day |
| `gap_days` | int | on the security's first row | Trading days from `prev_traded_date` to `date`; 1 when it traded the day before |
| `ret_cc` | double | on the security's first row | ln(`adj_close` ÷ previous `adj_close`) |
| `ret_overnight` | double | on the security's first row | ln(`adj_open` ÷ previous `adj_close`) |
| `ret_intraday` | double | no | ln(`adj_close` ÷ `adj_open`) |
| `vol_20d` | double | fewer than 20 returns so far | Standard deviation of `ret_cc` over the 20 rows ending on this day |
| `turnover_20d` | double | fewer than 20 rows so far | Mean `turnover` over the 20 rows ending on this day, ₹ |
| `turnover_rank` | int | where `turnover_20d` is null | Rank of `turnover_20d` among all securities that day; 1 is the most traded |

- `ret_cc` = `ret_overnight` + `ret_intraday`.
- "Previous" is the security's previous traded day. When `gap_days` > 1 the return spans a
  suspension or a non-traded stretch; filter on `gap_days = 1` for clean one-day returns.
- These are price returns. Dividends are not included.
- `vol_20d`, `turnover_20d` and `turnover_rank` include the day itself. A rule that picks stocks
  for a trade on day D must use the values from D's previous trading day.

## `core.minute_bars`

One row per security per minute with at least one trade. Stocks and ETFs only. From
`raw.equity_1m` (Zerodha Kite).

| Column | Type | Unit | Null | Meaning |
|---|---|---|---|---|
| `ts` | timestamp | IST | no | Start of the minute; 09:15 to 15:29 on a normal day |
| `date` | date | | no | Trading day of `ts` |
| `sid` | text | | no | Stable security id |
| `symbol` | text | | no | Kite trading symbol; after a rename, the symbol with the latest data |
| `open`, `high`, `low`, `close` | double | ₹ | no | Prices as traded within the minute |
| `volume` | bigint | shares | no | Shares traded in the minute |
| `adj_factor` | double | | if the security has no daily row that day | The security's `adj_factor` for that day, from `daily_prices` |

- Prices are as traded. Multiply by `adj_factor` to compare across a split.
- The universe is about 600 symbols: Nifty 500 members, anything trading over ₹25 crore a day, and
  the ETFs NIFTYBEES, BANKBEES and JUNIORBEES. A security enters when it qualifies and stays for
  250 sessions.
- A minute with no trade has no row. A liquid stock has 375 rows on a normal day.
- Pre-open and post-close sessions are not included.
- After a rename the store holds the same history under the old and the new symbol (ICICIPRULI
  and ICICILIFE, SETFGOLD and SBIGOLD). This table keeps one copy per security per day.
- Coverage is 2023-10-03 to 2026-11-08.

## `core.corporate_actions`

One row per action NSE announced, with an ex-date from 2021 on. From `raw.corp_actions`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `sid` | text | if the ISIN never traded in the store | Stable security id |
| `symbol` | text | no | Symbol in the announcement |
| `isin` | text | where NSE gives none | ISIN in the announcement |
| `company` | text | no | Company name |
| `ex_date` | date | where NSE gives none | First day the security trades without the entitlement |
| `record_date` | date | where NSE gives none | Record date |
| `kind` | text | no | `dividend`, `split`, `bonus`, `rights`, `buyback`, `consolidation` or `other` |
| `subject` | text | no | NSE's own description, unparsed |
| `factor` | double | unless `split`, `bonus` or `consolidation` | Price multiplier applied to days before `ex_date` |
| `face_value` | double | where NSE gives none | Face value before the action, ₹ |

There is no key: a company can announce two actions with the same ex-date. Dividend amounts are in
`subject` as text and are not parsed.

## `core.indices`

One row per NSE index seen in the daily table or the minute table.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `index_key` | text | no | Canonical id, upper case: `NIFTY 50`, `NIFTY BANK`, `INDIA VIX` |
| `name_daily` | text | if not in the daily table | Name in `raw.index_daily`, e.g. `Nifty 50` |
| `name_minute` | text | if not in the minute table | Name on Kite, e.g. `NIFTY 50` |
| `has_daily` | boolean | no | Has rows in `index_daily` |
| `has_minute` | boolean | no | Has rows in `index_minute_bars` |
| `has_members` | boolean | no | Has rows in `index_members` |

The key is the name in upper case. Six minute-table names do not match their daily name that
way and are mapped by hand in `02_indices.sql`: `NIFTY CONSUMPTION`, `NIFTY FIN SERVICE`,
`NIFTY HEALTHCARE`, `NIFTY INFRA`, `NIFTY OIL AND GAS` and `NIFTY PVT BANK`.

## `core.index_daily`

One row per index per day. From `raw.index_daily` (the store's `index` table, NSE's index archive).

| Column | Type | Unit | Null | Meaning |
|---|---|---|---|---|
| `date` | date | | no | Trading day |
| `index_key` | text | | no | Canonical index id |
| `open`, `high`, `low`, `close` | double | points | `open`, `high`, `low` where NSE gives none | Index level |
| `ret_cc` | double | | on the index's first row | ln(`close` ÷ previous `close`) |
| `volume` | bigint | shares | where NSE gives none | Shares traded in the members |
| `turnover` | double | ₹ | where NSE gives none | Value traded in the members (source is in crore) |
| `pe`, `pb` | double | ratio | where NSE gives none | Price to earnings, price to book |
| `div_yield` | double | % | where NSE gives none | Dividend yield |

These are price indices, not total-return indices.

## `core.index_minute_bars`

One row per index per minute. From `raw.equity_1m`, the 22 index symbols.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `ts` | timestamp | no | Start of the minute, IST |
| `date` | date | no | Trading day of `ts` |
| `index_key` | text | no | Canonical index id |
| `open`, `high`, `low`, `close` | double | no | Index level within the minute |

There is no volume. Coverage is 2023-10-03 to 2026-11-08.

## `core.index_members`

One row per security in an index on each snapshot. From `raw.index_constituents`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `index_key` | text | no | Canonical index id |
| `sid` | text | no | Stable security id |
| `symbol` | text | no | Symbol in the snapshot |
| `industry` | text | where NSE gives none | NSE industry label in the snapshot |
| `as_of` | date | no | Day the snapshot was taken |
| `is_latest` | boolean | no | From the index's most recent snapshot |

A snapshot is stored only when NSE's file changes. The first is 2026-10-24, so membership and
industry before that date are not known. Thirteen indices are tracked: Nifty 50, 500, Total
Market, Midcap 100, Smallcap 250, Bank, IT, Auto, Pharma, FMCG, Metal, Realty and Energy.

## `core.commodity_daily`

One row per MCX commodity per day: the nearest futures contract at least 5 days from expiry. From
`raw.commodity` (MCX bhavcopy, futures only).

| Column | Type | Unit | Null | Meaning |
|---|---|---|---|---|
| `date` | date | | no | MCX trading day |
| `symbol` | text | | no | Commodity, e.g. `GOLD`, `CRUDEOIL` |
| `expiry` | date | | no | Expiry of the contract used that day |
| `open`, `high`, `low`, `close` | double | ₹ per quote unit | no | Contract prices |
| `prev_close` | double | ₹ per quote unit | no | The same contract's previous close |
| `ret_cc` | double | | no | ln(`close` ÷ `prev_close`) |
| `volume` | bigint | `volume_unit` | no | Quantity traded |
| `volume_unit` | text | | no | Unit of `volume`, e.g. `GRMS`, `BBL` |
| `turnover` | double | ₹ | no | Value traded (source is in lakh) |
| `open_interest` | bigint | lots | no | Open contracts at the close |

- `ret_cc` uses the same contract's previous close, so it has no jump on the day the contract
  rolls. A return computed from one day's `close` to the next would.
- MCX trades on some NSE holidays, so its days do not match `trading_days`.

## `core.us_securities`

One row per US-listed symbol. From `raw.us_symbols` and the latest `raw.us_sectors`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `symbol` | text | no | Listing symbol |
| `yahoo_symbol` | text | no | Symbol used on Yahoo |
| `name` | text | no | Security name |
| `exchange` | text | no | Listing exchange |
| `kind` | text | no | Type of security, as classified from the listing |
| `is_etf` | boolean | no | Exchange-traded fund |
| `sector`, `industry` | text | if not in the Nasdaq screener | Nasdaq's labels |
| `country` | text | if not in the Nasdaq screener | Country of the company |
| `ipo_year` | int | where unknown | Year of listing |
| `cap_bucket` | text | if not in the Nasdaq screener | `mega`, `large`, `mid`, `small` or `micro` by market value |
| `first_seen`, `last_seen` | date | no | First and last listing snapshot it appeared in |

Test symbols are excluded. Listing snapshots start on 2026-09-26, so symbols delisted before then
are missing.

## `core.us_daily_prices`

One row per US symbol per day. From `raw.us_equity` (Yahoo).

| Column | Type | Unit | Null | Meaning |
|---|---|---|---|---|
| `date` | date | | no | US trading day |
| `symbol` | text | | no | Listing symbol |
| `open`, `high`, `low`, `close` | double | $ | no | Prices adjusted for splits only |
| `adj_close` | double | $ | no | Close adjusted for splits and dividends |
| `volume` | bigint | shares | no | Shares traded |
| `dividend` | double | $ per share | no (0 when none) | Dividend with this ex-date |
| `split` | double | ratio | no (0 when none) | Split ratio effective this day |
| `ret_cc` | double | | on the symbol's first row | ln(`adj_close` ÷ previous `adj_close`) |

`ret_cc` here is a total return, unlike the NSE tables. Coverage runs from 1962 for the oldest
symbols and includes only symbols listed on or after 2026-09-26.

---

## Settled while building

Checked against the full data on 2026-12-07.

1. `(sid, date)` is unique in `daily_prices`.
2. `turnover` is in rupees in both bhavcopy layouts. The old layout ends on 2024-01-01.
3. `deliv_qty` and `deliv_pct` are null in about 10% of rows and `avg_price` rarely; `trades`,
   `last` and `prev_close` are never null.
4. All 582 Kite stock symbols map to a `sid`, including across symbol changes.
5. `raw.securities.n_days` counts every series (block deals, T+0), which is why RELIANCE showed
   1,325 against 1,305 trading days. `core.securities.n_days` counts EQ and BE only.
6. Yahoo's `open`, `high`, `low` and `close` are split-adjusted.
7. Commodity `volume_unit` values are `KGS`, `GRMS`, `BBL`, `MMBTU`, `MT`, `BALES`, `CANDY` and
   `MWH`.
