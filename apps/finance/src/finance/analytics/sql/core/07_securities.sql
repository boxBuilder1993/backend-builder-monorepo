-- kind: table
-- key: sid
-- needs: core.daily_prices, core.minute_bars, raw.securities, raw.equity_master, raw.index_constituents, raw.kite_instruments
-- One NSE security that has traded in EQ or BE. Industry and index membership are the latest
-- snapshot's, not history: see core.index_members.
with s as (
    select sid, arg_max(symbol, date) as symbol, arg_max(isin, date) as isin,
           arg_max(series, date) as series, min(date) as first_date, max(date) as last_date,
           count(*) as n_days
    from core.daily_prices group by 1
),
master as (
    select isin, any_value(company) as company, min(listing_date) as listing_date,
           any_value(face_value) as face_value
    from raw.equity_master group by 1
),
latest as (select "index" as index_key, max(as_of) as as_of from raw.index_constituents group by 1),
member as (
    select coalesce(x.sid, c.isin) as sid, c."index" as index_key, c.industry
    from raw.index_constituents c
    join latest l on l.index_key = c."index" and l.as_of = c.as_of
    left join raw.securities x using (isin)
),
labels as (
    select sid, max(industry) as industry, list(distinct index_key order by index_key) as indices
    from member group by 1
),
kite as (
    select tradingsymbol as symbol, any_value(instrument_token) as kite_token
    from raw.kite_instruments where segment = 'NSE' group by 1
),
minute as (select distinct sid from core.minute_bars)
select s.sid, s.symbol, s.isin, m.company, s.series, m.listing_date, m.face_value,
       s.first_date, s.last_date, s.n_days,
       s.last_date = (select max(date) from core.daily_prices) as is_active,
       l.industry, coalesce(l.indices, []::varchar[]) as indices,
       b.sid is not null as has_minute_bars, k.kite_token
from s
left join master m using (isin)
left join labels l using (sid)
left join kite k using (symbol)
left join minute b using (sid)
