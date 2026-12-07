"""``python -m finance.analytics build``: build the catalog on this host and print what was made."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from finance.analytics import CatalogError, build, connect, tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m finance.analytics")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the catalog from the mirror and swap it in")
    b.add_argument("--root", type=Path, default=None, help="the mirror (default: the store's)")
    b.add_argument("--out", type=Path, default=None, help="the warehouse directory")
    b.add_argument("--threads", type=int, default=None)
    sub.add_parser("tables", help="list the tables of the catalog in use")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            report = build(args.root, args.out, threads=args.threads)
            for t in report.tables:
                print(f"  core.{t.table:<20} {t.rows:>12,} rows  {t.seconds:>7.1f}s")
            for name, lacking in report.skipped.items():
                print(f"  core.{name:<20} skipped: needs {', '.join(lacking)}")
            print(f"catalog {report.catalog} ({report.seconds:.0f}s)")
        else:
            con = connect(postgres=False)
            for row in tables(con).iter_rows():
                print(
                    f"  {row[0]:<28} {row[3] if row[3] is not None else '':>12}"
                    f"  {row[4] or ''}  {row[5] or ''}"
                )
    except CatalogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
