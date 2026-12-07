-- kind: table
-- key: index_key
-- needs: raw.index_daily, raw.equity_1m, raw.index_constituents, raw.kite_instruments
-- One NSE index, under one key for the daily table, the minute table and the constituent files.
-- The key is the upper-cased name Kite and the constituent files use; `alias` lists the indices
-- NSE's daily archive names differently.
with alias(name_minute, name_daily) as (
    values ('NIFTY CONSUMPTION', 'Nifty India Consumption'),
           ('NIFTY FIN SERVICE', 'Nifty Financial Services'),
           ('NIFTY HEALTHCARE', 'Nifty Healthcare Index'),
           ('NIFTY INFRA', 'Nifty Infrastructure'),
           ('NIFTY OIL AND GAS', 'Nifty Oil & Gas'),
           ('NIFTY PVT BANK', 'Nifty Private Bank')
),
daily as (
    select d.name_daily, coalesce(a.name_minute, upper(d.name_daily)) as index_key
    from (select distinct index_name as name_daily from raw.index_daily) d
    left join alias a using (name_daily)
),
minute as (
    select distinct symbol as name_minute, symbol as index_key
    from raw.equity_1m
    where symbol in (select tradingsymbol from raw.kite_instruments where segment = 'INDICES')
       or symbol like 'NIFTY %' or symbol = 'INDIA VIX'
),
members as (select distinct "index" as index_key from raw.index_constituents),
keys as (
    select index_key from daily union select index_key from minute union select index_key from members
)
select k.index_key, d.name_daily, m.name_minute,
       d.name_daily is not null as has_daily,
       m.name_minute is not null as has_minute,
       c.index_key is not null as has_members
from keys k
left join daily d using (index_key)
left join minute m using (index_key)
left join members c using (index_key)
