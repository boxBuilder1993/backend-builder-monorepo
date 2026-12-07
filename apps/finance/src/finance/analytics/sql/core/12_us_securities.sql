-- kind: table
-- key: symbol
-- needs: raw.us_symbols, raw.us_sectors
-- One US-listed symbol, with the Nasdaq screener's latest labels. Test symbols are left out.
with labels as (
    select * from raw.us_sectors
    qualify row_number() over (partition by symbol order by as_of desc) = 1
)
select y.symbol, y.yahoo as yahoo_symbol, y.name, y.exchange, y.kind, y.etf as is_etf,
       x.sector, x.industry, x.country, x.ipo_year, x.cap_bucket, y.first_seen, y.last_seen
from raw.us_symbols y left join labels x using (symbol)
where not y.test
