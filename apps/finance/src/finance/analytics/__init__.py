"""finance.analytics: the analyst's side of the store. See docs/finance-warehouse.md.

One DuckDB catalog over the mirror, in three schemas: ``raw`` (the store's tables as they are),
``core`` (analysis-ready tables, one SQL file each under ``sql/core``) and ``marts`` (the data
dictionary, and tables built for a question). ``build`` makes the catalog; ``connect`` opens it
read-only, which is the first cell of every notebook::

    from finance import analytics
    con = analytics.connect()
    analytics.tables(con)
"""

from finance.analytics.catalog import (
    Built,
    CatalogError,
    Report,
    TableSpec,
    build,
    catalog_path,
    dictionary,
    specs,
    warehouse_dir,
)
from finance.analytics.session import connect, describe, sample, tables

__all__ = [
    "Built",
    "CatalogError",
    "Report",
    "TableSpec",
    "build",
    "catalog_path",
    "connect",
    "describe",
    "dictionary",
    "sample",
    "specs",
    "tables",
    "warehouse_dir",
]
