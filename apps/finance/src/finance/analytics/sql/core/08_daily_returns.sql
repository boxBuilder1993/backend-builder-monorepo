-- kind: table
-- partition: year
-- key: sid, date
-- needs: core.daily_prices, core.trading_days
-- Log returns of one security on one day, from adjusted prices. "Previous" is the security's own
-- previous traded day; gap_days says how many trading days back that was.
with td as (select date, row_number() over (order by date) as day_no from core.trading_days),
p as (
    select p.date, p.sid, p.symbol, p.adj_open, p.adj_close, p.turnover, td.day_no,
           lag(p.date) over w as prev_traded_date,
           lag(td.day_no) over w as prev_no,
           lag(p.adj_close) over w as prev_adj_close
    from core.daily_prices p join td using (date)
    window w as (partition by p.sid order by p.date)
),
r as (
    select date, sid, symbol, prev_traded_date, (day_no - prev_no)::int as gap_days, turnover,
           case when adj_close > 0 and prev_adj_close > 0 then ln(adj_close / prev_adj_close) end as ret_cc,
           case when adj_open > 0 and prev_adj_close > 0 then ln(adj_open / prev_adj_close) end as ret_overnight,
           case when adj_close > 0 and adj_open > 0 then ln(adj_close / adj_open) end as ret_intraday
    from p
),
v as (
    select *,
           case when count(ret_cc) over w20 = 20 then stddev_samp(ret_cc) over w20 end as vol_20d,
           case when count(*) over w20 = 20 then avg(turnover) over w20 end as turnover_20d
    from r
    window w20 as (partition by sid order by date rows between 19 preceding and current row)
)
select date, sid, symbol, prev_traded_date, gap_days, ret_cc, ret_overnight, ret_intraday,
       vol_20d, turnover_20d,
       case when turnover_20d is not null
            then (rank() over (partition by date order by turnover_20d desc nulls last))::int
       end as turnover_rank
from v
