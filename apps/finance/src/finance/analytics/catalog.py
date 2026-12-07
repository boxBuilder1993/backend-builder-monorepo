"""Building the catalog: raw views over the mirror, the core tables written as Parquet, the
dictionary. Runtime-free: a function over two directories, tested on a synthetic mirror.

A build never touches the catalog in use. It writes its Parquet and its DuckDB file under
``builds/<stamp>/``, checks every key and every column against the dictionary, and only then
repoints the ``catalog.duckdb`` link at the new file. A failed build leaves the previous catalog as
it was. Each build's database has its own path, so a process that reconnects gets the new one:
DuckDB hands a path that is already open in the process the instance it has.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# duckdb types its results loosely; the tests check the tables.

from __future__ import annotations

import os
import re
import resource
import shutil
import time
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import duckdb

from finance import settings
from finance.mirror import data_home, mirror_dir

RAW_DAYS = {
    "equity": "equity",
    "equity_1m": "equity_1m",
    "index_daily": "index",
    "commodity": "commodity",
    "us_equity": "us_equity",
    "us_listings": "us_listings",
}
"""raw view -> the store's per-day table under parquet/<table>/year=YYYY/."""
RAW_REFS = (
    "corp_actions",
    "equity_master",
    "holidays",
    "index_constituents",
    "kite_instruments",
    "securities",
    "symbol_changes",
    "us_sectors",
    "us_symbols",
)
"""raw views over the whole-table files under parquet/reference/."""
KEEP_BUILDS = 2
"""The build in use and the one before it: a notebook opened before a rebuild keeps reading its
own files until it reconnects."""
BUILD_MEMORY = os.environ.get("FINANCE_WAREHOUSE_MEMORY", "8GB")


class CatalogError(RuntimeError):
    """The catalog cannot be built or opened; the message says what to fix."""


@dataclass(frozen=True)
class TableSpec:
    """One core table: its query and what the build holds it to."""

    name: str
    sql: str
    key: tuple[str, ...] = ()
    partition: str | None = None
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Built:
    table: str
    rows: int
    seconds: float


@dataclass
class Report:
    catalog: Path
    build_dir: Path
    tables: list[Built] = field(default_factory=list[Built])
    skipped: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    """core table -> the relations it needs that this mirror does not have."""
    seconds: float = 0.0


def warehouse_dir() -> Path:
    """~/.local/share/finance/warehouse/: the catalog and the builds behind it. A convention, like
    the mirror's location."""
    return data_home() / "finance" / "warehouse"


def catalog_path() -> Path:
    return warehouse_dir() / "catalog.duckdb"


_HEADER = re.compile(r"^--\s*(kind|key|partition|needs):\s*(.*)$")


def specs() -> list[TableSpec]:
    """The core tables in build order: sql/core/NN_<name>.sql, with a ``-- key:``, ``-- partition:``
    and ``-- needs:`` header."""
    out: list[TableSpec] = []
    files = resources.files("finance.analytics") / "sql" / "core"
    for entry in sorted(files.iterdir(), key=lambda e: e.name):
        if not entry.name.endswith(".sql"):
            continue
        text = entry.read_text(encoding="utf-8")
        head: dict[str, str] = {}
        for line in text.splitlines():
            m = _HEADER.match(line.strip())
            if m:
                head[m.group(1)] = m.group(2).strip()

        def names(key: str, head: dict[str, str] = head) -> tuple[str, ...]:
            return tuple(p.strip() for p in head.get(key, "").split(",") if p.strip())

        out.append(
            TableSpec(
                name=entry.name.removesuffix(".sql").split("_", 1)[1],
                sql=text.strip().rstrip(";"),
                key=names("key"),
                partition=head.get("partition") or None,
                needs=names("needs"),
            )
        )
    return out


def dictionary() -> dict[str, dict[str, Any]]:
    """columns.toml: "core.<table>" -> {row, source, columns: {name: {doc, unit?, null?}}}."""
    text = (resources.files("finance.analytics") / "columns.toml").read_text(encoding="utf-8")
    doc = tomllib.loads(text)
    return {
        f"{schema}.{table}": body
        for schema, tables in doc.items()
        for table, body in tables.items()
    }


def raise_file_limit() -> None:
    """A per-day table is thousands of small files and the default soft limit is 1024 open ones:
    lift this process's soft limit to its hard limit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))


def _lit(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _raw_views(con: duckdb.DuckDBPyConnection, root: Path) -> set[str]:
    made: set[str] = set()
    for view, table in RAW_DAYS.items():
        if any((root / "parquet" / table).glob("year=*/*.parquet")):
            glob = (root / "parquet" / table / "*" / "*.parquet").as_posix()
            con.execute(
                f"create view raw.{view} as select * exclude (year) "
                f"from read_parquet({_lit(glob)}, hive_partitioning = true, union_by_name = true)"
            )
            made.add(f"raw.{view}")
    for ref in RAW_REFS:
        path = root / "parquet" / "reference" / f"{ref}.parquet"
        if path.exists():
            con.execute(
                f"create view raw.{ref} as select * from read_parquet({_lit(path.as_posix())})"
            )
            made.add(f"raw.{ref}")
    return made


def _write(con: duckdb.DuckDBPyConnection, spec: TableSpec, build_dir: Path) -> None:
    """Run the table's query into Parquet under the build and point core.<name> at the files."""
    dest = build_dir / "core" / spec.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if spec.partition == "year":
        con.execute(
            f"copy (select *, year(date) as year from ({spec.sql})) to {_lit(dest.as_posix())} "
            "(format parquet, partition_by (year), compression zstd)"
        )
        if not any(dest.glob("year=*/*.parquet")):
            raise CatalogError(f"core.{spec.name}: the query returned no rows")
        glob = (dest / "*" / "*.parquet").as_posix()
        source = (
            f"select * exclude (year) from read_parquet({_lit(glob)}, hive_partitioning = true)"
        )
    elif spec.partition is None:
        dest.mkdir(parents=True, exist_ok=True)
        file = dest / "data.parquet"
        con.execute(
            f"copy ({spec.sql}) to {_lit(file.as_posix())} (format parquet, compression zstd)"
        )
        source = f"select * from read_parquet({_lit(file.as_posix())})"
    else:
        raise CatalogError(f"core.{spec.name}: unknown partition {spec.partition!r}")
    con.execute(f"create view core.{spec.name} as {source}")


def _one(con: duckdb.DuckDBPyConnection, sql: str) -> Any:
    return con.execute(sql).fetchall()[0][0]


def _columns(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> list[tuple[str, str]]:
    rows = con.execute(
        "select column_name, data_type from information_schema.columns "
        "where table_schema = ? and table_name = ? order by ordinal_position",
        [schema, table],
    ).fetchall()
    return [(str(r[0]), str(r[1])) for r in rows]


def _check(con: duckdb.DuckDBPyConnection, spec: TableSpec, entry: dict[str, Any] | None) -> None:
    """The contract of a core table: every column documented, the key unique and never null."""
    name = f"core.{spec.name}"
    if entry is None:
        raise CatalogError(f"{name}: no entry in columns.toml")
    have = [c for c, _ in _columns(con, "core", spec.name)]
    documented = list(entry.get("columns", {}))
    missing = [c for c in have if c not in documented]
    extra = [c for c in documented if c not in have]
    if missing or extra:
        raise CatalogError(
            f"{name}: columns.toml does not match the table (undocumented: {missing}; "
            f"documented but absent: {extra})"
        )
    if not spec.key:
        return
    absent = [k for k in spec.key if k not in have]
    if absent:
        raise CatalogError(f"{name}: key column(s) {absent} are not in the table")
    cols = ", ".join(spec.key)
    nulls = _one(
        con, f"select count(*) from {name} where " + " or ".join(f"{k} is null" for k in spec.key)
    )
    if nulls:
        raise CatalogError(f"{name}: {nulls} row(s) with a null in the key ({cols})")
    dups = _one(
        con, f"select count(*) from (select 1 from {name} group by {cols} having count(*) > 1)"
    )
    if dups:
        raise CatalogError(f"{name}: {dups} duplicated key(s) on ({cols})")


def _marts(
    con: duckdb.DuckDBPyConnection,
    built: list[tuple[TableSpec, int]],
    raw: set[str],
    docs: dict[str, dict[str, Any]],
    root: Path,
    build_dir: Path,
    stamp: datetime,
) -> None:
    """marts.tables and marts.columns (the dictionary, readable from SQL) and marts.build."""
    con.execute(
        "create table marts.tables (schema_name varchar, table_name varchar, row_meaning varchar, "
        "source varchar, key_columns varchar, partitioned_by varchar, row_count bigint, "
        "first_date date, last_date date)"
    )
    con.execute(
        "create table marts.columns (schema_name varchar, table_name varchar, position integer, "
        "column_name varchar, data_type varchar, unit varchar, null_when varchar, "
        "description varchar)"
    )
    for spec, rows in built:
        entry = docs[f"core.{spec.name}"]
        cols = _columns(con, "core", spec.name)
        first, last = (None, None)
        if any(c == "date" for c, _ in cols):
            first, last = con.execute(
                f"select min(date), max(date) from core.{spec.name}"
            ).fetchall()[0]
        con.execute(
            "insert into marts.tables values ('core', ?, ?, ?, ?, ?, ?, ?, ?)",
            [spec.name, entry.get("row"), entry.get("source"), ", ".join(spec.key) or None,
             spec.partition, rows, first, last],
        )  # fmt: skip
        for i, (col, dtype) in enumerate(cols, start=1):
            d = entry["columns"][col]
            con.execute(
                "insert into marts.columns values ('core', ?, ?, ?, ?, ?, ?, ?)",
                [spec.name, i, col, dtype, d.get("unit"), d.get("null", "never"), d.get("doc")],
            )
    for name in sorted(raw):
        table = name.split(".", 1)[1]
        con.execute(
            "insert into marts.tables values "
            "('raw', ?, null, 'the store, unchanged', null, null, null, null, null)",
            [table],
        )
        for i, (col, dtype) in enumerate(_columns(con, "raw", table), start=1):
            con.execute(
                "insert into marts.columns values ('raw', ?, ?, ?, ?, null, null, null)",
                [table, i, col, dtype],
            )
    con.execute(
        "create table marts.build as select ?::timestamptz as built_at, ?::varchar as mirror, "
        "?::varchar as build_dir",
        [stamp, root.as_posix(), build_dir.as_posix()],
    )


def _prune(builds: Path, keep: Path) -> None:
    """Drop every build but the newest KEEP_BUILDS; never the one just made."""
    old = sorted((p for p in builds.iterdir() if p.is_dir()), key=lambda p: p.name)
    for path in old[:-KEEP_BUILDS]:
        if path != keep:
            shutil.rmtree(path, ignore_errors=True)


def build(
    root: Path | None = None,
    out: Path | None = None,
    *,
    threads: int | None = None,
    memory: str = BUILD_MEMORY,
) -> Report:
    """Build the catalog from the mirror at ``root`` into ``out`` and swap it in.

    A core table whose ``needs`` are not all present (a mirror without that data) is skipped and
    named in the report. Anything else that goes wrong raises CatalogError and leaves the catalog
    that was there untouched."""
    root = root or mirror_dir(settings.HF_REPO)
    out = out or warehouse_dir()
    started = time.monotonic()
    stamp = datetime.now(UTC)
    tag = stamp.strftime("%Y%m%dT%H%M%S%fZ")
    build_dir = out / "builds" / tag
    database = build_dir / "catalog.duckdb"
    final = out / "catalog.duckdb"
    build_dir.mkdir(parents=True)
    raise_file_limit()
    docs = dictionary()
    report = Report(catalog=final, build_dir=build_dir)
    con = duckdb.connect(database.as_posix())
    try:
        spill = out / "tmp"
        spill.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"set memory_limit = {_lit(memory)}; set temp_directory = {_lit(spill.as_posix())}; "
            "set enable_progress_bar = false"
        )
        if threads:
            con.execute(f"set threads = {int(threads)}")
        for schema in ("raw", "core", "marts"):
            con.execute(f"create schema {schema}")
        have = _raw_views(con, root)
        if not have:
            raise CatalogError(f"no store tables under {root / 'parquet'}")
        done: list[tuple[TableSpec, int]] = []
        for spec in specs():
            lacking = [n for n in spec.needs if n not in have]
            if lacking:
                report.skipped[spec.name] = lacking
                continue
            t0 = time.monotonic()
            try:
                _write(con, spec, build_dir)
            except duckdb.Error as exc:
                raise CatalogError(f"core.{spec.name}: {exc}") from exc
            _check(con, spec, docs.get(f"core.{spec.name}"))
            rows = int(_one(con, f"select count(*) from core.{spec.name}"))
            have.add(f"core.{spec.name}")
            done.append((spec, rows))
            report.tables.append(Built(spec.name, rows, round(time.monotonic() - t0, 2)))
        _marts(con, done, {n for n in have if n.startswith("raw.")}, docs, root, build_dir, stamp)
        con.execute("checkpoint")
    except BaseException:
        con.close()
        shutil.rmtree(build_dir, ignore_errors=True)
        raise
    con.close()
    link = out / f".catalog-{tag}.link"
    link.symlink_to(database.relative_to(out))
    os.replace(link, final)
    _prune(out / "builds", build_dir)
    report.seconds = round(time.monotonic() - started, 2)
    return report
