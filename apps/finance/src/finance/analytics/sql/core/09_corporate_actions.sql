-- kind: table
-- needs: raw.corp_actions, raw.securities
-- One corporate action NSE announced. No key: a company can announce two with one ex-date.
select s.sid, a.symbol, a.isin, a.company, a.ex_date, a.record_date, a.kind, a.subject,
       a.factor, a.face_value
from raw.corp_actions a left join raw.securities s using (isin)
