-- kind: table
-- partition: year
-- key: index_key, ts
-- needs: raw.equity_1m, core.indices
-- One NSE index in one minute, from Kite. No volume: an index does not trade.
select b.ts, cast(b.ts as date) as date, i.index_key, b.open, b.high, b.low, b.close
from raw.equity_1m b join core.indices i on i.name_minute = b.symbol
