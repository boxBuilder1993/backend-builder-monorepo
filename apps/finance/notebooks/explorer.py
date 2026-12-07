import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Explorer")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    from finance import analytics

    con = analytics.connect()
    return alt, con, mo


@app.cell
def _(mo):
    mo.md("""
    # Explorer

    One security: what it is, its prices as traded and adjusted, its returns, its corporate
    actions, and a day of minute bars.
    """)


@app.cell
def _(con, mo):
    _symbols = con.sql("select distinct symbol from core.securities order by symbol").pl()
    symbol = mo.ui.dropdown(
        options=_symbols["symbol"].to_list(), value="RELIANCE", label="Symbol", searchable=True
    )
    symbol
    return (symbol,)


@app.cell
def _(con, mo, symbol):
    security = mo.sql(
        f"""
        -- a symbol can have been used by more than one security: take the latest
        select * from core.securities
        where symbol = '{symbol.value}'
        order by last_date desc
        limit 1
        """,
        engine=con,
    )
    return (security,)


@app.cell
def _(con, mo, security):
    sid = security["sid"][0]
    prices = mo.sql(
        f"""
        select p.date, p.symbol, p.close, p.adj_close, p.adj_factor, p.volume, p.turnover,
               p.deliv_pct, r.ret_cc, r.ret_overnight, r.ret_intraday, r.vol_20d, r.turnover_rank
        from core.daily_prices p join core.daily_returns r using (sid, date)
        where p.sid = '{sid}'
        order by p.date
        """,
        engine=con,
        output=False,
    )
    return prices, sid


@app.cell
def _(alt, mo, prices):
    _long = prices.unpivot(
        index="date", on=["close", "adj_close"], variable_name="price", value_name="inr"
    )
    _chart = (
        alt.Chart(_long)
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("inr:Q", title="INR", scale=alt.Scale(zero=False)),
            color=alt.Color("price:N", title=None),
            tooltip=["date:T", "price:N", "inr:Q"],
        )
        .properties(height=320, title="Close: as traded and adjusted for splits and bonuses")
    )
    mo.ui.altair_chart(_chart)


@app.cell
def _(mo, prices):
    _r = prices.drop_nulls("ret_cc")
    mo.hstack(
        [
            mo.stat(f"{len(prices):,}", label="Days traded"),
            mo.stat(f"{_r['ret_cc'].mean() * 1e4:.1f} bps", label="Mean daily return"),
            mo.stat(f"{_r['ret_cc'].std() * 100:.2f}%", label="Daily volatility"),
            mo.stat(f"{_r['ret_overnight'].mean() * 1e4:.1f} bps", label="Mean overnight"),
            mo.stat(f"{_r['ret_intraday'].mean() * 1e4:.1f} bps", label="Mean intraday"),
        ],
        justify="start",
    )


@app.cell
def _(con, mo, sid):
    _df = mo.sql(
        f"""
        select ex_date, kind, subject, factor
        from core.corporate_actions
        where sid = '{sid}'
        order by ex_date desc
        """,
        engine=con,
    )


@app.cell
def _(con, mo, sid):
    _days = con.sql(
        "select distinct date from core.minute_bars where sid = ? order by date desc", params=[sid]
    ).pl()
    day = mo.ui.dropdown(
        options=[str(d) for d in _days["date"]],
        value=str(_days["date"][0]) if len(_days) else None,
        label="Minute bars on",
        searchable=True,
    )
    day if len(_days) else mo.md("_No minute bars for this security._")
    return (day,)


@app.cell
def _(alt, con, day, mo, sid):
    mo.stop(day.value is None)
    bars = mo.sql(
        f"""
        select ts, open, high, low, close, volume
        from core.minute_bars
        where sid = '{sid}' and date = date '{day.value}'
        order by ts
        """,
        engine=con,
        output=False,
    )
    _chart = (
        alt.Chart(bars)
        .mark_line()
        .encode(
            x=alt.X("ts:T", title=None),
            y=alt.Y("close:Q", title="INR", scale=alt.Scale(zero=False)),
            tooltip=["ts:T", "close:Q", "volume:Q"],
        )
        .properties(height=260, title=f"Minute closes on {day.value}")
    )
    mo.ui.altair_chart(_chart)


if __name__ == "__main__":
    app.run()
