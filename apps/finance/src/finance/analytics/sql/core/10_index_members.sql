-- kind: table
-- key: index_key, sid, as_of
-- needs: raw.index_constituents, raw.securities
-- One security in one index on one snapshot of NSE's constituent file.
select c."index" as index_key, coalesce(s.sid, c.isin) as sid, c.symbol, c.industry, c.as_of,
       c.as_of = max(c.as_of) over (partition by c."index") as is_latest
from raw.index_constituents c left join raw.securities s using (isin)
