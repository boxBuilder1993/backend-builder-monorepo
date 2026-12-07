"""The analytics catalog on a synthetic mirror: every core table builds, holds its key and matches
the dictionary; prices adjust across a split; a renamed symbol's two copies of minute history
collapse to one; a failed build leaves the catalog in use alone. No network, no Postgres."""

# ruff: noqa: E501  (the SQL reads better unwrapped)

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from finance import analytics
from finance.analytics import catalog

START = date(2025, 6, 2)  # a Monday
DAYS = [d for d in (START + timedelta(days=i) for i in range(44)) if d.weekday() < 5]
"""32 weekdays: enough for the 20-day windows."""
SPLIT_DAY = DAYS[10]
RENAME_DAY = DAYS[25]
MINUTE_DAYS = DAYS[-2:]
SHORT_DAY = DAYS[-1]
"""A 60-minute session, like Muhurat."""
SECURITIES = {"AAA": "INAAA", "BBB": "INBBB", "SPL": "INSPL", "REN": "INREN"}
"""symbol -> isin. REN trades as OLD before RENAME_DAY."""


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def _equity(root: Path) -> None:
    for i, d in enumerate(DAYS):
        rows: list[dict[str, Any]] = []
        for j, (symbol, isin) in enumerate(SECURITIES.items()):
            if symbol == "BBB" and i == 5:
                continue  # a day BBB did not trade
            shown = "OLD" if symbol == "REN" and d < RENAME_DAY else symbol
            half = 0.5 if symbol == "SPL" and d >= SPLIT_DAY else 1.0
            close = (100.0 + i + 10 * j) * half
            rows.append(
                {
                    "date": d,
                    "isin": isin,
                    "symbol": shown,
                    "series": "BE" if symbol == "BBB" else "EQ",
                    "instrument": "STK",
                    "open": close * 0.99,
                    "high": close * 1.01,
                    "low": close * 0.98,
                    "close": close,
                    "last": close,
                    "prev_close": close - half,
                    "volume": 1000 * (j + 1),
                    "turnover": 1e7 * (j + 1),
                    "trades": 50,
                    "avg_price": close,
                    "deliv_qty": 400,
                    "deliv_pct": 40.0,
                    "fmt": "udiff",
                }
            )
        rows.append({**rows[0], "isin": "INBOND", "symbol": "BOND", "series": "GS"})
        _write(pl.DataFrame(rows), root / f"parquet/equity/year={d.year}/equity_{d:%Y%m%d}.parquet")


def _bars(day: date, symbol: str, minutes: int, base: float, volume: int) -> pl.DataFrame:
    ts = [
        datetime.combine(day, datetime.min.time()) + timedelta(hours=9, minutes=15 + i)
        for i in range(minutes)
    ]
    return pl.DataFrame(
        {
            "ts": ts,
            "symbol": [symbol] * minutes,
            "token": [abs(hash(symbol)) % 10_000] * minutes,
            "open": [base + i * 0.01 for i in range(minutes)],
            "high": [base + i * 0.01 + 0.05 for i in range(minutes)],
            "low": [base + i * 0.01 - 0.05 for i in range(minutes)],
            "close": [base + i * 0.01 + 0.02 for i in range(minutes)],
            "volume": [volume] * minutes,
        }
    ).with_columns(pl.col("ts").cast(pl.Datetime("us")), pl.col("volume").cast(pl.Int64))


def _minute(root: Path) -> None:
    for d in MINUTE_DAYS:
        n = 60 if d == SHORT_DAY else 375
        frames = [
            _bars(d, "AAA", n, 130.0, 500),
            _bars(d, "REN", n, 160.0, 700),
            _bars(d, "NIFTY 50", n, 25_000.0, 0),
            _bars(d, "NIFTY FIN SERVICE", n, 23_000.0, 0),
            _bars(d, "GHOST", n, 10.0, 5),  # never traded in EQ or BE: left out
        ]
        if d == MINUTE_DAYS[0]:  # the same history again under the symbol before the rename
            frames.append(_bars(d, "OLD", n, 160.0, 700))
        _write(
            pl.concat(frames),
            root / f"parquet/equity_1m/year={d.year}/equity_1m_{d:%Y%m%d}.parquet",
        )


def _index_and_commodity(root: Path) -> None:
    for i, d in enumerate(DAYS):
        idx = pl.DataFrame(
            {
                "date": [d] * 3,
                "index_name": ["Nifty 50", "Nifty Financial Services", "India VIX"],
                "open": [25_000.0 + i, 23_000.0 + i, None],
                "high": [25_100.0 + i, 23_100.0 + i, None],
                "low": [24_900.0 + i, 22_900.0 + i, None],
                "close": [25_050.0 + i, 23_050.0 + i, 12.0 + i / 10],
                "points_change": [1.0, 1.0, 0.1],
                "change_pct": [0.0, 0.0, 0.0],
                "volume": [10_000, 5_000, None],
                "turnover_cr": [2.5, 1.5, None],
                "pe": [21.0, 18.0, None],
                "pb": [3.0, 2.5, None],
                "div_yield": [1.3, 1.1, None],
            }
        )
        _write(idx, root / f"parquet/index/year={d.year}/index_{d:%Y%m%d}.parquet")
        near, far = d + timedelta(days=3), d + timedelta(days=40)
        com = pl.DataFrame(
            {
                "date": [d, d],
                "symbol": ["GOLD", "GOLD"],
                "instrument": ["FUTCOM", "FUTCOM"],
                "expiry": [near, far],
                "open": [1.0, 100.0 + i],
                "high": [1.0, 102.0 + i],
                "low": [1.0, 99.0 + i],
                "close": [1.0, 101.0 + i],
                "prev_close": [1.0, 100.0 + i],
                "volume": [1, 500],
                "value_lakh": [1.0, 250.0],
                "open_interest": [1, 90],
                "volume_desc": ["1.000 GRMS", "500.000 grms"],
            }
        )
        _write(com, root / f"parquet/commodity/year={d.year}/commodity_{d:%Y%m%d}.parquet")


def _reference(root: Path) -> None:
    ref = root / "parquet/reference"
    isins = list(SECURITIES.values())
    _write(
        pl.DataFrame(
            {
                "isin": [*isins, "INBOND"],
                "sid": [*isins, "INBOND"],
                "first_date": [DAYS[0]] * 5,
                "last_date": [DAYS[-1]] * 5,
                "last_symbol": [*SECURITIES, "BOND"],
                "n_days": [len(DAYS)] * 5,
            }
        ),
        ref / "securities.parquet",
    )
    _write(
        pl.DataFrame(
            {
                "ex_date": [SPLIT_DAY, DAYS[3], DAYS[4]],
                "record_date": [SPLIT_DAY, None, None],
                "isin": ["INSPL", "INAAA", "INNEVER"],
                "symbol": ["SPL", "AAA", "NEVER"],
                "series": ["EQ", "EQ", "EQ"],
                "company": ["Split Ltd", "Aaa Ltd", "Never Ltd"],
                "face_value": [10.0, 10.0, 10.0],
                "subject": [
                    "Face Value Split From Rs 10 To Rs 5",
                    "Dividend - Rs 2 Per Share",
                    "Bonus 1:1",
                ],
                "kind": ["split", "dividend", "other"],
                "factor": [0.5, None, None],
            }
        ),
        ref / "corp_actions.parquet",
    )
    _write(
        pl.DataFrame(
            {
                "symbol": ["AAA", "REN"],
                "company": ["Aaa Ltd", "Renamed Ltd"],
                "series": ["EQ", "EQ"],
                "listing_date": [date(2010, 1, 4), date(2015, 6, 1)],
                "paid_up_value": [10.0, 10.0],
                "market_lot": [1, 1],
                "isin": ["INAAA", "INREN"],
                "face_value": [10.0, 2.0],
            }
        ),
        ref / "equity_master.parquet",
    )
    snaps = [DAYS[0], DAYS[20]]
    members = {snaps[0]: ["AAA", "BBB"], snaps[1]: ["AAA", "REN"]}
    rows = [
        {
            "index": idx,
            "symbol": s,
            "isin": SECURITIES[s],
            "company": f"{s} Ltd",
            "industry": "Financial Services" if s == "AAA" else "Chemicals",
            "series": "EQ",
            "as_of": snap,
        }
        for snap, symbols in members.items()
        for s in symbols
        for idx in (["NIFTY 50", "NIFTY 500"] if s == "AAA" else ["NIFTY 500"])
    ]
    _write(pl.DataFrame(rows), ref / "index_constituents.parquet")
    _write(
        pl.DataFrame(
            {
                "instrument_token": [11, 12, 13, 21, 22],
                "exchange_token": ["1", "2", "3", "4", "5"],
                "tradingsymbol": ["AAA", "REN", "GHOST", "NIFTY 50", "NIFTY FIN SERVICE"],
                "name": ["AAA", "REN", "GHOST", "NIFTY 50", "NIFTY FIN SERVICE"],
                "segment": ["NSE", "NSE", "NSE", "INDICES", "INDICES"],
                "instrument_type": ["EQ"] * 5,
                "exchange": ["NSE"] * 5,
                "tick_size": [0.05] * 5,
                "lot_size": [1] * 5,
            }
        ),
        ref / "kite_instruments.parquet",
    )
    _write(
        pl.DataFrame(
            {
                "symbol": ["XYZ", "ETF1", "ZTEST"],
                "yahoo": ["XYZ", "ETF1", "ZTEST"],
                "name": ["Xyz Inc", "An ETF", "A test issue"],
                "exchange": ["NASDAQ", "NYSE", "NASDAQ"],
                "kind": ["stock", "etf", "stock"],
                "etf": [False, True, False],
                "test": [False, False, True],
                "first_seen": [DAYS[0]] * 3,
                "last_seen": [DAYS[-1]] * 3,
                "n_snapshots": [3, 3, 3],
            }
        ),
        ref / "us_symbols.parquet",
    )
    _write(
        pl.DataFrame(
            {
                "symbol": ["XYZ", "XYZ"],
                "name": ["Xyz Inc", "Xyz Inc"],
                "sector": ["Old", "Technology"],
                "industry": ["Old", "Software"],
                "country": ["United States"] * 2,
                "ipo_year": [1999, 1999],
                "cap_bucket": ["mid", "large"],
                "as_of": [DAYS[0], DAYS[10]],
            }
        ),
        ref / "us_sectors.parquet",
    )


def _us(root: Path) -> None:
    for i, d in enumerate(DAYS[:5]):
        us = pl.DataFrame(
            {
                "date": [d],
                "symbol": ["XYZ"],
                "open": [50.0 + i],
                "high": [51.0 + i],
                "low": [49.0 + i],
                "close": [50.5 + i],
                "adj_close": [50.0 + i],
                "volume": [1_000_000],
                "dividend": [0.0],
                "split": [0.0],
            }
        )
        _write(us, root / f"parquet/us_equity/year={d.year}/us_equity_{d:%Y%m%d}.parquet")


def synthetic_mirror(root: Path) -> Path:
    _equity(root)
    _minute(root)
    _index_and_commodity(root)
    _reference(root)
    _us(root)
    return root


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> duckdb.DuckDBPyConnection:
    """The catalog built from the synthetic mirror into the data home, opened as a notebook would."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("BACKEND_BUILDER_DATABASE_URL", raising=False)
    report = analytics.build(synthetic_mirror(tmp_path / "mirror"))
    assert report.skipped == {}
    assert report.catalog == analytics.catalog_path()
    return analytics.connect()


def rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple[Any, ...]]:
    return con.execute(sql).fetchall()


def test_every_core_table_is_built_and_documented(built: duckdb.DuckDBPyConnection) -> None:
    names = {s.name for s in analytics.specs()}
    assert len(names) == 13
    listed = analytics.tables(built)
    core = listed.filter(pl.col("table").str.starts_with("core."))
    assert set(core["table"]) == {f"core.{n}" for n in names}
    assert all(n > 0 for n in core["row_count"])
    assert "raw.equity" in set(listed["table"])
    # the dictionary reaches SQL: every core column has a meaning, and describe() returns them
    undocumented = rows(
        built,
        "select count(*) from marts.columns where schema_name = 'core' and description is null",
    )
    assert undocumented == [(0,)]
    described = analytics.describe(built, "daily_prices")
    assert described["column_name"].to_list()[:3] == ["date", "sid", "symbol"]
    assert analytics.sample(built, "core.trading_days", 3).height == 3
    with pytest.raises(analytics.CatalogError, match="no table"):
        analytics.describe(built, "core.nope; drop table x")


def test_daily_prices_keep_eq_and_be_and_adjust_across_the_split(
    built: duckdb.DuckDBPyConnection,
) -> None:
    assert rows(built, "select distinct series from core.daily_prices order by 1") == [
        ("BE",),
        ("EQ",),
    ]
    assert rows(built, "select count(*) from core.daily_prices where symbol = 'BOND'") == [(0,)]
    before, after = rows(
        built,
        f"select close, adj_factor, adj_close, volume, adj_volume from core.daily_prices "
        f"where sid = 'INSPL' and date in (date '{DAYS[9]}', date '{SPLIT_DAY}') order by date",
    )
    assert before[1] == 0.5 and before[2] == pytest.approx(before[0] * 0.5)
    assert before[4] == before[3] * 2
    assert after[1] == 1.0 and after[2] == after[0]
    # the traded close halves on the split day; the adjusted return does not see it
    ret = rows(
        built,
        f"select ret_cc from core.daily_returns where sid = 'INSPL' and date = date '{SPLIT_DAY}'",
    )
    assert abs(ret[0][0]) < 0.02
    # a dividend carries no factor and adjusts nothing
    assert rows(built, "select distinct adj_factor from core.daily_prices where sid = 'INAAA'") == [
        (1.0,)
    ]


def test_daily_returns_decompose_and_mark_gaps(built: duckdb.DuckDBPyConnection) -> None:
    worst = rows(
        built,
        "select max(abs(ret_cc - (ret_overnight + ret_intraday))) from core.daily_returns "
        "where ret_cc is not null",
    )
    assert worst[0][0] < 1e-12
    first = rows(
        built,
        f"select ret_cc, ret_overnight, ret_intraday is not null, gap_days, prev_traded_date "
        f"from core.daily_returns where sid = 'INAAA' and date = date '{DAYS[0]}'",
    )
    assert first == [(None, None, True, None, None)]
    # BBB skipped DAYS[5]: its next row spans two trading days
    assert rows(
        built,
        f"select gap_days, prev_traded_date from core.daily_returns "
        f"where sid = 'INBBB' and date = date '{DAYS[6]}'",
    ) == [(2, DAYS[4])]
    # 20-row windows: null until there are 20, and the rank orders that day's turnover
    assert rows(
        built,
        f"select count(*) from core.daily_returns where date = date '{DAYS[18]}' and turnover_20d is not null",
    ) == [(0,)]
    ranked = rows(
        built,
        f"select symbol, turnover_rank from core.daily_returns where date = date '{DAYS[-1]}' order by turnover_rank",
    )
    assert [r[0] for r in ranked] == ["REN", "SPL", "BBB", "AAA"]
    assert [r[1] for r in ranked] == [1, 2, 3, 4]


def test_a_renamed_security_is_one_sid_and_one_copy_of_its_minute_bars(
    built: duckdb.DuckDBPyConnection,
) -> None:
    assert rows(
        built,
        "select symbol, n_days, has_minute_bars, kite_token, company from core.securities where sid = 'INREN'",
    ) == [("REN", len(DAYS), True, 12, "Renamed Ltd")]
    assert rows(
        built, "select distinct symbol from core.daily_prices where sid = 'INREN' order by 1"
    ) == [("OLD",), ("REN",)]
    per_day = rows(
        built,
        "select date, symbol, count(*) from core.minute_bars where sid = 'INREN' group by 1, 2 order by 1",
    )
    assert per_day == [(MINUTE_DAYS[0], "REN", 375), (MINUTE_DAYS[1], "REN", 60)]
    # indices and a symbol that never traded stay out of the stock table
    assert rows(built, "select distinct symbol from core.minute_bars order by 1") == [
        ("AAA",),
        ("REN",),
    ]
    assert rows(built, "select count(*) from core.minute_bars where adj_factor is null") == [(0,)]
    assert rows(
        built,
        f"select min(ts)::time::varchar, max(ts)::time::varchar from core.minute_bars where date = date '{MINUTE_DAYS[0]}'",
    ) == [("09:15:00", "15:29:00")]


def test_indices_share_one_key_across_the_daily_and_minute_tables(
    built: duckdb.DuckDBPyConnection,
) -> None:
    assert rows(
        built,
        "select index_key, name_daily, name_minute, has_daily, has_minute, has_members from core.indices order by 1",
    ) == [
        ("INDIA VIX", "India VIX", None, True, False, False),
        ("NIFTY 50", "Nifty 50", "NIFTY 50", True, True, True),
        ("NIFTY 500", None, None, False, False, True),
        ("NIFTY FIN SERVICE", "Nifty Financial Services", "NIFTY FIN SERVICE", True, True, False),
    ]
    assert rows(
        built,
        "select count(distinct d.date) from core.index_daily d join core.index_minute_bars m using (index_key, date) where index_key = 'NIFTY FIN SERVICE'",
    ) == [(2,)]
    turnover, ret = rows(
        built,
        f"select turnover, ret_cc from core.index_daily where index_key = 'NIFTY 50' and date = date '{DAYS[1]}'",
    )[0]
    assert turnover == 2.5e7
    assert ret == pytest.approx(math.log(25_051.0 / 25_050.0))
    assert rows(
        built,
        "select sid, is_latest from core.index_members where index_key = 'NIFTY 500' order by as_of, sid",
    ) == [
        ("INAAA", False),
        ("INBBB", False),
        ("INAAA", True),
        ("INREN", True),
    ]
    assert rows(built, "select industry, indices from core.securities where sid = 'INAAA'") == [
        ("Financial Services", ["NIFTY 50", "NIFTY 500"])
    ]
    assert rows(built, "select industry, indices from core.securities where sid = 'INBBB'") == [
        (None, [])
    ]


def test_trading_days_come_from_the_data(built: duckdb.DuckDBPyConnection) -> None:
    assert rows(built, "select count(*), min(date), max(date) from core.trading_days") == [
        (len(DAYS), DAYS[0], DAYS[-1])
    ]
    first, second, friday = rows(
        built,
        f"select prev_date, next_date, day_of_week, days_since_prev, is_week_start, is_week_end "
        f"from core.trading_days where date in (date '{DAYS[0]}', date '{DAYS[1]}', date '{DAYS[4]}') order by date",
    )
    assert first == (None, DAYS[1], 1, None, True, False)
    assert second == (DAYS[0], DAYS[2], 2, 1, False, False)
    assert friday == (DAYS[3], DAYS[5], 5, 1, False, True)
    assert rows(
        built,
        f"select days_since_prev, is_week_start from core.trading_days where date = date '{DAYS[5]}'",
    ) == [(3, True)]
    assert rows(built, "select date from core.trading_days where is_month_end order by 1") == [
        (date(2025, 6, 30),)
    ]
    assert rows(
        built,
        "select date, session_minutes, n_minute_symbols from core.trading_days where is_special_session",
    ) == [(SHORT_DAY, 60, 2)]
    assert rows(
        built,
        f"select session_minutes, n_minute_symbols, n_securities from core.trading_days where date = date '{DAYS[0]}'",
    ) == [(None, 0, 4)]
    # the latest day is never a week or month end: the next day has not arrived
    assert rows(
        built,
        f"select is_week_end, is_month_end, next_date from core.trading_days where date = date '{DAYS[-1]}'",
    ) == [(False, False, None)]


def test_the_other_tables_hold_what_the_dictionary_says(built: duckdb.DuckDBPyConnection) -> None:
    # the contract nearest expiry is skipped; units are upper-cased; lakh becomes rupees
    assert rows(
        built,
        f"select expiry, close, volume_unit, turnover, round(ret_cc, 6) from core.commodity_daily where date = date '{DAYS[0]}'",
    ) == [(DAYS[0] + timedelta(days=40), 101.0, "GRMS", 250.0e5, round(math.log(101 / 100), 6))]
    assert rows(built, "select sid, kind, factor from core.corporate_actions order by ex_date") == [
        ("INAAA", "dividend", None),
        (None, "other", None),
        ("INSPL", "split", 0.5),
    ]
    assert rows(
        built, "select symbol, is_etf, sector, cap_bucket from core.us_securities order by 1"
    ) == [
        ("ETF1", True, None, None),
        ("XYZ", False, "Technology", "large"),
    ]
    us = rows(built, "select ret_cc from core.us_daily_prices order by date")
    assert us[0] == (None,) and us[1][0] == pytest.approx(math.log(51 / 50))


def test_the_notebook_connection_cannot_write(built: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(duckdb.Error):
        built.execute("create table core.scratch as select 1")
    with pytest.raises(duckdb.Error):
        built.execute("delete from marts.tables")


def test_connect_without_a_catalog_says_how_to_build_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    with pytest.raises(analytics.CatalogError, match="make warehouse"):
        analytics.connect()


def test_a_mirror_without_minute_bars_skips_what_needs_them(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    _equity(root)
    _reference(root)
    report = analytics.build(root, tmp_path / "out")
    assert [t.table for t in report.tables] == [
        "daily_prices",
        "corporate_actions",
        "index_members",
        "us_securities",
    ]
    assert report.skipped["minute_bars"] == ["raw.equity_1m", "core.indices"]
    assert report.skipped["trading_days"] == ["core.minute_bars", "core.index_minute_bars"]


def test_a_failed_build_leaves_the_catalog_in_use_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, out = synthetic_mirror(tmp_path / "mirror"), tmp_path / "out"
    first = analytics.build(root, out)
    good = analytics.specs()

    def broken() -> list[analytics.TableSpec]:
        # daily_returns keyed on date alone: four securities share each day
        return [
            analytics.TableSpec(s.name, s.sql, ("date",), s.partition, s.needs)
            if s.name == "daily_returns"
            else s
            for s in good
        ]

    monkeypatch.setattr(catalog, "specs", broken)
    with pytest.raises(analytics.CatalogError, match=r"core\.daily_returns: \d+ duplicated key"):
        analytics.build(root, out)
    assert sorted(p.name for p in (out / "builds").iterdir()) == [first.build_dir.name]
    assert [p.name for p in out.iterdir() if p.name.startswith(".catalog-")] == []
    con = analytics.connect(out / "catalog.duckdb", postgres=False)
    assert con.execute("select count(*) from core.daily_returns").fetchall()[0][0] > 0


def test_an_undocumented_column_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = synthetic_mirror(tmp_path / "mirror")
    docs = analytics.dictionary()
    del docs["core.indices"]["columns"]["has_members"]
    monkeypatch.setattr(catalog, "dictionary", lambda: docs)
    with pytest.raises(
        analytics.CatalogError, match=r"core\.indices: columns\.toml does not match.*has_members"
    ):
        analytics.build(root, tmp_path / "out")
    assert not (tmp_path / "out" / "catalog.duckdb").exists()


def test_rebuilds_swap_the_catalog_and_keep_two_builds(tmp_path: Path) -> None:
    root, out = synthetic_mirror(tmp_path / "mirror"), tmp_path / "out"
    first = analytics.build(root, out)
    held = analytics.connect(out / "catalog.duckdb", postgres=False)
    second = analytics.build(root, out)
    # a connection opened before the rebuild still reads its own build
    assert (
        held.execute("select count(*) from core.daily_prices").fetchall()[0][0] == 4 * len(DAYS) - 1
    )
    third = analytics.build(root, out)
    assert sorted(p.name for p in (out / "builds").iterdir()) == sorted(
        [second.build_dir.name, third.build_dir.name]
    )
    assert not first.build_dir.exists()
    fresh = analytics.connect(out / "catalog.duckdb", postgres=False)
    assert fresh.execute("select build_dir from marts.build").fetchall() == [
        (third.build_dir.as_posix(),)
    ]
