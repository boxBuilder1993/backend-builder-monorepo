-- kind: table
-- key: index_key, date
-- needs: raw.index_daily, core.indices
-- One NSE index on one day. Price indices, not total-return ones.
select d.date, i.index_key, d.open, d.high, d.low, d.close,
       case when d.close > 0 and lag(d.close) over w > 0
            then ln(d.close / lag(d.close) over w) end as ret_cc,
       d.volume, d.turnover_cr * 1e7 as turnover, d.pe, d.pb, d.div_yield
from raw.index_daily d join core.indices i on i.name_daily = d.index_name
window w as (partition by i.index_key order by d.date)
