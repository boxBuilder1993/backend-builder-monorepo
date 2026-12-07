-- kind: table
-- partition: year
-- key: sid, date
-- needs: raw.equity, raw.securities, raw.corp_actions
-- One NSE security on one day it traded, EQ and BE series, with traded and adjusted prices.
-- The adjustment is the one finance.ml.data.equity_adj makes: the product of the split, bonus and
-- consolidation factors with an ex-date after the day.
with eq as (
    select e.date, coalesce(s.sid, e.isin) as sid, e.symbol, e.isin, e.series,
           e.open, e.high, e.low, e.close, e.last, e.prev_close, e.avg_price,
           e.volume, e.turnover, e.trades, e.deliv_qty, e.deliv_pct
    from raw.equity e left join raw.securities s using (isin)
    where e.series in ('EQ', 'BE')
),
actions as (
    select ex_date, isin, symbol, factor from raw.corp_actions
    where factor is not null and ex_date is not null
),
by_isin as (
    select a.ex_date, a.factor, s.sid from actions a join raw.securities s using (isin)
),
days as (select symbol, date, any_value(sid) as sid from eq group by 1, 2),
by_symbol as (
    select a.ex_date, a.factor, d.sid
    from (select a.* from actions a anti join raw.securities s using (isin)) a
    asof left join days d on a.symbol = d.symbol and a.ex_date <= d.date
),
factors as (
    select sid, ex_date, product(factor) as f
    from (select * from by_isin union all select * from by_symbol)
    where sid is not null
    group by 1, 2
),
cum as (
    select sid, ex_date,
           exp(sum(ln(f)) over (partition by sid order by ex_date desc
                                rows between unbounded preceding and current row)) as cum
    from factors
)
select eq.date, eq.sid, eq.symbol, eq.isin, eq.series,
       eq.open, eq.high, eq.low, eq.close, eq.last, eq.prev_close, eq.avg_price,
       eq.volume, eq.turnover, eq.trades, eq.deliv_qty, eq.deliv_pct,
       coalesce(c.cum, 1.0) as adj_factor,
       eq.open * coalesce(c.cum, 1.0) as adj_open,
       eq.high * coalesce(c.cum, 1.0) as adj_high,
       eq.low * coalesce(c.cum, 1.0) as adj_low,
       eq.close * coalesce(c.cum, 1.0) as adj_close,
       (eq.volume / coalesce(c.cum, 1.0))::bigint as adj_volume
from eq asof left join cum c on eq.sid = c.sid and eq.date < c.ex_date
