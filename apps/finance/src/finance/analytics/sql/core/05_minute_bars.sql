-- kind: table
-- partition: year
-- key: sid, ts
-- needs: raw.equity_1m, core.indices, core.daily_prices
-- One security in one minute it traded, from Kite: stocks and ETFs, prices as traded.
-- Kite's history is stored under the symbol current when it was fetched, so a symbol maps to the
-- security that most recently traded under it; a symbol that never traded in EQ or BE is left out.
-- After a rename the store holds the same history under the old symbol and the new one: for each
-- security and day the bars of the symbol with the latest data are kept, the other copy dropped.
with sym as (select symbol, arg_max(sid, date) as sid from core.daily_prices group by 1),
days as (
    select symbol, cast(ts as date) as date, count(*) as bars
    from raw.equity_1m
    where symbol not in (select name_minute from core.indices where name_minute is not null)
    group by 1, 2
),
latest as (select symbol, max(date) as last_date from days group by 1),
pick as (
    select d.symbol, d.date, s.sid
    from days d join sym s using (symbol) join latest l using (symbol)
    qualify row_number() over (partition by s.sid, d.date
                               order by l.last_date desc, d.bars desc, d.symbol) = 1
)
select b.ts, k.date, k.sid, b.symbol, b.open, b.high, b.low, b.close, b.volume, p.adj_factor
from raw.equity_1m b
join pick k on k.symbol = b.symbol and k.date = cast(b.ts as date)
left join core.daily_prices p on p.sid = k.sid and p.date = k.date
