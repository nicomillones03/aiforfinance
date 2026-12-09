"""Step 1: the answer sheet.

For every US company on NYSE/AMEX/Nasdaq, on 30 June of each year 1985-2024, record:
  y = 1 if a takeover of it was (estimated to be) announced in the following 12 months, else 0.
Companies whose takeover was already announced but not yet completed on that date are dropped
(the answer is already public, so they'd teach the model nothing useful).

Announcement month is estimated from prices: the biggest monthly jump (>=10%) in the 12 months
up to the delisting. If there's no such jump, we assume it was announced 4 months before completion.

Then each CRSP stock is matched to its Compustat company (financials) for that date.
Output: data/labels.parquet, data/labels_summary.json
"""
import os, json
import pandas as pd, numpy as np
import wrds

u = open(os.path.expanduser('~/.pgpass')).read().strip().split(':')[3]
db = wrds.Connection(wrds_username=u)

COMMON = """sharetype='NS' and securitytype='EQTY' and securitysubtype='COM'
            and usincflg='Y' and issuertype in ('ACOR','CORP') and primaryexch in ('N','A','Q')"""

# 1. Universe: one row per company per 30 June
uni = db.raw_sql(f"""
    select permno, mthcaldt as pred_date, mthcap as mktcap, cusip, siccd, primaryexch
    from crsp.msf_v2
    where extract(month from mthcaldt)=6 and mthcaldt between '1985-01-01' and '2024-12-31'
      and mthprc is not null and {COMMON}
""", date_cols=['pred_date'])
print("universe rows", len(uni))

# 2. Completed takeovers
mer = db.raw_sql("""
    select permno, delistingdt, delpaymenttype, delpermno
    from crsp.stkdelists where delactiontype='MER' and delistingdt >= '1984-01-01'
""", date_cols=['delistingdt'])

# 3. Monthly returns of targets in the 12 months up to delisting -> estimate announcement month
rets = db.raw_sql("""
    select m.permno, m.mthcaldt, m.mthret
    from crsp.msf_v2 m join crsp.stkdelists d on m.permno=d.permno
    where d.delactiontype='MER' and d.delistingdt >= '1984-01-01'
      and m.mthcaldt > d.delistingdt - interval '13 months' and m.mthcaldt <= d.delistingdt + interval '1 month'
""", date_cols=['mthcaldt'])
db_link = db.raw_sql("""
    select permno, gvkey, public_date from wrdsapps_finratio.firm_ratio
    where extract(month from public_date)=6 and public_date >= '1985-01-01'
""", date_cols=['public_date'])
sec = db.raw_sql("select gvkey, substr(cusip,1,8) as cusip8 from comp.security where cusip is not null")
db.close()

rets = rets.dropna(subset=['mthret'])
big = rets[rets.mthret >= 0.10].sort_values('mthret').groupby('permno').tail(1)
mer = mer.merge(big[['permno', 'mthcaldt', 'mthret']], on='permno', how='left')
mer['ann_from_price'] = mer.mthcaldt.notna()
fallback = mer.delistingdt - pd.DateOffset(months=4)
mer['ann_date'] = mer.mthcaldt.where(mer.ann_from_price, fallback)
# an announcement can't be after completion
mer['ann_date'] = mer[['ann_date', 'delistingdt']].min(axis=1)
mer['ann_jump'] = mer.mthret

# 4. Label each (company, 30 June)
df = uni.merge(mer[['permno', 'delistingdt', 'ann_date', 'ann_from_price', 'ann_jump', 'delpaymenttype', 'delpermno']],
               on='permno', how='left')
end = df.pred_date + pd.DateOffset(years=1)
df['y'] = ((df.ann_date > df.pred_date) & (df.ann_date <= end)).astype(int)
df['pending'] = (df.ann_date <= df.pred_date) & (df.delistingdt > df.pred_date)
n_pending = int(df.pending.sum())
df = df[~df.pending].drop(columns='pending')

# 5. Match to Compustat: first the WRDS ratios link, then CUSIP
# match on year (both are June) -- the two sources date 'end of June' differently on weekends
db_link['year'] = db_link.public_date.dt.year
link = db_link.drop_duplicates(['permno', 'year'])[['permno', 'year', 'gvkey']]
df['year'] = df.pred_date.dt.year
df = df.merge(link, on=['permno', 'year'], how='left')
sec = sec.drop_duplicates('cusip8')
df = df.merge(sec.rename(columns={'gvkey': 'gvkey_cusip', 'cusip8': 'cusip'}), on='cusip', how='left')
df['match'] = np.where(df.gvkey.notna(), 'ratios link', np.where(df.gvkey_cusip.notna(), 'cusip', 'none'))
df['gvkey'] = df.gvkey.fillna(df.gvkey_cusip)
df = df.drop(columns='gvkey_cusip')
df['year'] = df.pred_date.dt.year

os.makedirs('data', exist_ok=True)
df.to_parquet('data/labels.parquet', index=False)

by_year = df.groupby('year').agg(firms=('y', 'size'), takeovers=('y', 'sum'),
                                  matched=('gvkey', lambda s: s.notna().mean())).reset_index()
by_year['rate'] = by_year.takeovers / by_year.firms
pos = df[df.y == 1]
summary = dict(
    rows=len(df), firms=int(df.permno.nunique()), positives=int(df.y.sum()),
    base_rate=float(df.y.mean()), dropped_pending=n_pending,
    ann_from_price_share=float(pos.ann_from_price.mean()),
    median_jump=float(pos.ann_jump.median()),
    match_share=float(df.gvkey.notna().mean()),
    match_share_pos=float(pos.gvkey.notna().mean()),
    match_by_method=df.match.value_counts().to_dict(),
    payment=pos.delpaymenttype.map(lambda x: {'CASH': 'Cash', 'STK': 'Stock', 'CST': 'Cash + stock'}.get(x, 'Other/unknown')).value_counts().to_dict(),
    by_year=by_year.round(4).to_dict(orient='records'),
)
json.dump(summary, open('data/labels_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summary.items() if k != 'by_year'}, indent=1, default=str))
