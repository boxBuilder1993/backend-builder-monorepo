-- kind: table
-- partition: year
-- key: symbol, date
-- needs: raw.us_equity
-- One US symbol on one day, from Yahoo. Prices are split-adjusted; adj_close also carries
-- dividends, so ret_cc is a total return.
select date, symbol, open, high, low, close, adj_close, volume, dividend, split,
       case when adj_close > 0 and lag(adj_close) over w > 0
            then ln(adj_close / lag(adj_close) over w) end as ret_cc
from raw.us_equity
window w as (partition by symbol order by date)
