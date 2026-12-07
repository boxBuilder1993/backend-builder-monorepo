import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Data dictionary")


@app.cell
def _():
    import marimo as mo
    from finance import analytics

    con = analytics.connect()
    return analytics, con, mo


@app.cell
def _(con, mo):
    _built = con.sql("select built_at, mirror from marts.build").pl().row(0)
    mo.md(
        f"""
        # Data dictionary

        Every table of the catalog, what one row of it is, and every column.
        `core` is what you query; `raw` is the store as it is, for tracing a number to its source.

        Catalog built **{_built[0]:%Y-%m-%d %H:%M %Z}** from `{_built[1]}`.
        """
    )


@app.cell
def _(analytics, con, mo):
    catalog = analytics.tables(con)
    mo.ui.table(catalog, selection=None, page_size=30)
    return (catalog,)


@app.cell
def _(catalog, mo):
    table = mo.ui.dropdown(
        options=catalog["table"].to_list(),
        value="core.daily_prices",
        label="Table",
        searchable=True,
    )
    table
    return (table,)


@app.cell
def _(analytics, con, mo, table):
    mo.vstack(
        [
            mo.md(f"## `{table.value}`"),
            mo.ui.table(analytics.describe(con, table.value), selection=None, page_size=40),
            mo.md("First rows"),
            mo.ui.table(analytics.sample(con, table.value, 20), selection=None),
        ]
    )


if __name__ == "__main__":
    app.run()
