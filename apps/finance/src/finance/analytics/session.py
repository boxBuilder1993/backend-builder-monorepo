"""The notebook's side: open the catalog read-only and look around it.

``connect`` is the first cell of every notebook. The connection cannot write to the catalog, and
the app's Postgres is attached read-only as ``app``, so a notebook can read prices and model scores
in one query and change neither.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# duckdb types its results loosely.

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import duckdb
import polars as pl

from finance.analytics.catalog import CatalogError, catalog_path, raise_file_limit, warehouse_dir

DATABASE_URL = "BACKEND_BUILDER_DATABASE_URL"
SESSION_MEMORY = os.environ.get("FINANCE_NOTEBOOK_MEMORY", "6GB")
"""A notebook's cap: the nightly worker shares the box."""


def connect(
    path: Path | None = None,
    *,
    postgres: bool | None = None,
    memory: str = SESSION_MEMORY,
    threads: int | None = 4,
) -> duckdb.DuckDBPyConnection:
    """The catalog, read-only. ``postgres=None`` attaches the app's database as ``app`` when
    BACKEND_BUILDER_DATABASE_URL is set and warns if that fails; True requires it; False skips
    it."""
    path = path or catalog_path()
    if not path.exists():
        raise CatalogError(f"no catalog at {path}: build it with `make warehouse APP=finance`")
    raise_file_limit()
    con = duckdb.connect(path.resolve().as_posix(), read_only=True)  # the build behind the link
    spill = warehouse_dir() / "tmp"
    spill.mkdir(parents=True, exist_ok=True)
    con.execute(f"set memory_limit = '{memory}'; set temp_directory = '{spill.as_posix()}'")
    if threads:
        con.execute(f"set threads = {int(threads)}")
    url = os.environ.get(DATABASE_URL)
    if postgres or (postgres is None and url):
        try:
            if not url:
                raise CatalogError(f"{DATABASE_URL} is not set")
            _attach_postgres(con, url)
        except (duckdb.Error, CatalogError) as exc:
            if postgres:
                raise CatalogError(f"cannot attach the app's database: {exc}") from exc
            warnings.warn(f"the app's database is not attached: {exc}", stacklevel=2)
    return con


def _attach_postgres(con: duckdb.DuckDBPyConnection, url: str) -> None:
    dsn = re.sub(r"^postgres(ql)?\+\w+://", "postgresql://", url).replace("'", "''")
    con.execute("install postgres; load postgres")
    con.execute(f"attach '{dsn}' as app (type postgres, read_only)")


def tables(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Every table of the catalog: what one row is, its key, its size and its dates."""
    return con.sql(
        "select schema_name || '.' || table_name as \"table\", row_meaning, key_columns, "
        "row_count, "
        "first_date, last_date, source from marts.tables order by schema_name, table_name"
    ).pl()


def _known(con: duckdb.DuckDBPyConnection, table: str) -> str:
    """``table`` as schema.name if the catalog has it; the names are never taken on trust."""
    rows = con.execute(
        "select schema_name || '.' || table_name from marts.tables "
        "where schema_name || '.' || table_name = ? or table_name = ? order by schema_name",
        [table, table],
    ).fetchall()
    if not rows:
        raise CatalogError(f"no table {table!r} in the catalog; see analytics.tables(con)")
    return str(rows[0][0])


def describe(con: duckdb.DuckDBPyConnection, table: str) -> pl.DataFrame:
    """The dictionary's entry for one table: each column's type, unit, when it is null, meaning.
    ``table`` is "core.daily_prices" or just "daily_prices" (core wins over raw)."""
    schema, name = _known(con, table).split(".", 1)
    return con.sql(
        "select column_name, data_type, unit, null_when, description from marts.columns "
        "where schema_name = ? and table_name = ? order by position",
        params=[schema, name],
    ).pl()


def sample(con: duckdb.DuckDBPyConnection, table: str, n: int = 10) -> pl.DataFrame:
    """The first ``n`` rows of a table, to see what the columns hold."""
    return con.sql(f"select * from {_known(con, table)} limit {int(n)}").pl()
