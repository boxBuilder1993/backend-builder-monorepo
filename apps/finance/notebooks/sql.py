import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="SQL")


@app.cell
def _():
    import marimo as mo
    from finance import analytics

    con = analytics.connect()
    return con, mo


@app.cell
def _(mo):
    mo.md("""
    # SQL

    The catalog is connected read-only as `con`. Add a SQL cell (the **SQL** button under a
    cell, engine `con`) and query `core.*`, `marts.*` or `raw.*`; the result is a dataframe
    the next cell can use. The cells below are examples: edit or delete them.

    Copy this notebook into `scratch/` for work you do not mean to keep.
    """)


@app.cell
def _(con, mo):
    _df = mo.sql(
        """
        select schema_name, table_name, row_meaning, key_columns, row_count, first_date, last_date
        from marts.tables
        where schema_name = 'core'
        order by table_name
        """,
        engine=con,
    )


@app.cell
def _(con, mo):
    _df = mo.sql(
        """
        -- the 20 most traded securities on the latest day, with their industry
        select r.turnover_rank, r.symbol, s.company, s.industry,
               round(r.turnover_20d / 1e7) as turnover_20d_cr,
               round(r.vol_20d * 100, 2) as vol_20d_pct,
               round(r.ret_cc * 100, 2) as ret_pct
        from core.daily_returns r join core.securities s using (sid)
        where r.date = (select max(date) from core.daily_returns) and r.turnover_rank <= 20
        order by r.turnover_rank
        """,
        engine=con,
    )


@app.cell
def _(con, mo):
    _df = mo.sql(
        """
        -- average close-to-close return by weekday, among each day's 500 most traded
        select d.day_of_week, dayname(r.date) as weekday, count(*) as stock_days,
               round(avg(r.ret_cc) * 1e4, 1) as mean_bps,
               round(avg(r.ret_overnight) * 1e4, 1) as overnight_bps,
               round(avg(r.ret_intraday) * 1e4, 1) as intraday_bps
        from core.daily_returns r join core.trading_days d using (date)
        where r.turnover_rank <= 500 and r.gap_days = 1 and not d.is_special_session
        group by 1, 2
        order by 1
        """,
        engine=con,
    )


if __name__ == "__main__":
    app.run()
