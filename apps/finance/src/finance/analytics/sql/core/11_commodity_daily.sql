-- kind: table
-- key: symbol, date
-- needs: raw.commodity
-- One MCX commodity on one day: the nearest futures contract at least 5 days from expiry (the
-- roll rule of finance.ml.data.commodity_continuous). The return is against the same contract's
-- previous close, so it has no jump on a roll day.
with near as (
    select * from raw.commodity
    where instrument = 'FUTCOM' and expiry - date >= 5
    qualify row_number() over (partition by date, symbol order by expiry) = 1
)
select date, symbol, expiry, open, high, low, close, prev_close,
       case when close > 0 and prev_close > 0 then ln(close / prev_close) end as ret_cc,
       volume,
       nullif(upper(trim(regexp_extract(volume_desc, '[A-Za-z].*$'))), '') as volume_unit,
       value_lakh * 1e5 as turnover, open_interest
from near
