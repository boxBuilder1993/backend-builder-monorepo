-- kind: table
-- key: date
-- needs: core.daily_prices, core.minute_bars, core.index_minute_bars
-- One day with NSE cash-market data. Derived from the data: the holiday table covers one year.
with d as (select date, count(*) as n_securities from core.daily_prices group by 1),
m as (select date, count(distinct sid) as n_minute_symbols from core.minute_bars group by 1),
s as (
    select date, count(*) as session_minutes
    from core.index_minute_bars where index_key = 'NIFTY 50' group by 1
),
x as (
    select d.date, lag(d.date) over (order by d.date) as prev_date,
           lead(d.date) over (order by d.date) as next_date,
           d.n_securities, coalesce(m.n_minute_symbols, 0) as n_minute_symbols, s.session_minutes
    from d left join m using (date) left join s using (date)
)
select date, prev_date, next_date,
       isodow(date)::int as day_of_week,
       (date - prev_date)::int as days_since_prev,
       prev_date is null or date_trunc('week', prev_date) <> date_trunc('week', date) as is_week_start,
       next_date is not null and date_trunc('week', next_date) <> date_trunc('week', date) as is_week_end,
       next_date is not null and date_trunc('month', next_date) <> date_trunc('month', date) as is_month_end,
       isodow(date) >= 6 or coalesce(session_minutes < 300, false) as is_special_session,
       session_minutes::int as session_minutes,
       n_securities::int as n_securities,
       n_minute_symbols::int as n_minute_symbols
from x
