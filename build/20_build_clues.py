"""Step 3: Group A clues for every company-year, each tied to the date it became public.

Accounts: Compustat QUARTERLY. A quarter is usable once its report date (rdq) is on/before 30 June.
  If the report date is missing: assume quarter end + 120 days (95% of reports are out within ~105).
  Income/sales items = sum of the last 4 published quarters (trailing 12 months); balance-sheet items = latest quarter.
  Stale accounts (latest usable quarter ended > 15 months before 30 June) are treated as missing.
Prices/returns: CRSP up to and including 30 June.
Industry consolidation: share of same-industry (2-digit SIC) companies listed a year earlier whose
  takeover had CLOSED (stock delisted by merger) in the 12 months up to 30 June.
Trimming: each continuous clue is capped at its 1st/99th percentile within its own year.
Output: data/clues.parquet, data/clues_summary.json
"""
import os, sys, json
import numpy as np, pandas as pd, wrds
sys.path.insert(0, os.path.dirname(__file__))
from framework import load_target, check_features

u = open(os.path.expanduser('~/.pgpass')).read().strip().split(':')[3]
db = wrds.Connection(wrds_username=u)
COMMON = """sharetype='NS' and securitytype='EQTY' and securitysubtype='COM'
            and usincflg='Y' and issuertype in ('ACOR','CORP') and primaryexch in ('N','A','Q')"""

fq = db.raw_sql("""
    select gvkey, datadate, rdq, atq, ceqq, cheq, dlttq, dlcq, ppentq, saleq, niq, oiadpq, oibdpq
    from comp.fundq
    where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'
      and datadate between '1981-01-01' and '2023-06-30'
""", date_cols=['datadate', 'rdq'])
rets = db.raw_sql(f"""
    select permno, mthcaldt, mthret from crsp.msf_v2
    where mthcaldt between '1984-07-01' and '2023-06-30' and {COMMON}
""", date_cols=['mthcaldt'])
june_all = db.raw_sql(f"""
    select permno, extract(year from mthcaldt)::int as year, siccd from crsp.msf_v2
    where extract(month from mthcaldt)=6 and mthcaldt between '1984-01-01' and '2023-06-30'
      and mthprc is not null and {COMMON}
""")
mer = db.raw_sql("select permno, delistingdt from crsp.stkdelists where delactiontype='MER'", date_cols=['delistingdt'])
# unit check for market cap (Apple, June 2020)
aapl = db.raw_sql("select mthcap from crsp.msf_v2 where permno=14593 and mthcaldt between '2020-06-01' and '2020-06-30'")
db.close()
print("Apple mktcap June 2020 raw value:", aapl.mthcap.iloc[0])

df = load_target()
df['gvkey'] = df.gvkey.astype('string')

# ---------- accounts ----------
fq['gvkey'] = fq.gvkey.astype('string')
fq = fq.sort_values(['gvkey', 'datadate', 'rdq']).drop_duplicates(['gvkey', 'datadate'], keep='last')
fq['public'] = fq.rdq.where(fq.rdq.notna() & (fq.rdq >= fq.datadate), fq.datadate + pd.Timedelta(days=120))
g = fq.groupby('gvkey', sort=False)
span3 = (fq.datadate - g.datadate.shift(3)).dt.days            # 4 consecutive quarters span ~273 days
ok4 = span3.between(250, 300)
for c in ['saleq', 'niq', 'oiadpq', 'oibdpq']:
    fq[c + '_ttm'] = g[c].transform(lambda s: s.rolling(4, min_periods=4).sum()).where(ok4)
span4 = (fq.datadate - g.datadate.shift(4)).dt.days
fq['sale_ttm_lag'] = g['saleq_ttm'].shift(4).where(span4.between(340, 390))
# a trailing figure is public only once all quarters in it are public
pub_ns = fq['public'].astype('int64')
fq['acct_public_date'] = pd.to_datetime(pub_ns.groupby(fq.gvkey, sort=False).transform(lambda s: s.rolling(8, min_periods=1).max()))
fq = fq.dropna(subset=['acct_public_date']).sort_values('acct_public_date')

left = df[df.gvkey.notna()].sort_values('pred_date')
m = pd.merge_asof(left, fq.drop(columns=['rdq', 'public']), left_on='pred_date', right_on='acct_public_date',
                  by='gvkey', direction='backward')
stale = m.datadate < m.pred_date - pd.DateOffset(months=15)
acct_cols = [c for c in fq.columns if c not in ('gvkey',)]
m.loc[stale, acct_cols] = np.nan
df = df.merge(m[['permno', 'year'] + acct_cols], on=['permno', 'year'], how='left')

# ---------- clues ----------
mcap = df.mktcap / 1e3   # CRSP is in $ thousands (Apple June 2020 = 1.56e9) -> $ millions like Compustat
assert 1.4e6 < aapl.mthcap.iloc[0] / 1e3 < 1.7e6
df['mktcap_musd'] = mcap
debt = df.dlttq.fillna(0) + df.dlcq.fillna(0)
pos = lambda s: s.where(s > 0)
df['roa'] = df.niq_ttm / pos(df.atq)
df['roic'] = df.oiadpq_ttm / pos(debt + df.ceqq)
df['mb'] = mcap / pos(df.ceqq)
df['tobin_q'] = (df.atq - df.ceqq + mcap) / pos(df.atq)
df['ebitda_ev'] = df.oibdpq_ttm / pos(mcap + debt - df.cheq.fillna(0))   # inverse of EV/EBITDA (works with losses)
df['sales_growth'] = df.saleq_ttm / pos(df.sale_ttm_lag) - 1
df['cash_assets'] = df.cheq / pos(df.atq)
df['leverage'] = debt / pos(df.atq)
df['log_mktcap'] = np.log(pos(mcap))
df['log_assets'] = np.log(pos(df.atq))
df['ppe_assets'] = df.ppentq / pos(df.atq)

# industry-adjusted 12-month return (Jul t-1 .. Jun t)
rets = rets.dropna(subset=['mthret'])
rets['year'] = np.where(rets.mthcaldt.dt.month >= 7, rets.mthcaldt.dt.year + 1, rets.mthcaldt.dt.year)
r12 = rets.groupby(['permno', 'year']).mthret.agg(ret_12m=lambda s: np.prod(1 + s) - 1, n='size').reset_index()
r12 = r12[r12.n >= 8].drop(columns='n')
df = df.merge(r12, on=['permno', 'year'], how='left')
df['sic2'] = (pd.to_numeric(df.siccd, errors='coerce') // 100).astype('Int64')
df['ind_adj_ret'] = df.ret_12m - df.groupby(['year', 'sic2']).ret_12m.transform('median')

# industry consolidation: closed takeovers in (30 Jun t-1, 30 Jun t] among firms listed at 30 Jun t-1
june_all['sic2'] = (pd.to_numeric(june_all.siccd, errors='coerce') // 100).astype('Int64')
june_all = june_all.merge(mer, on='permno', how='left')
start = pd.to_datetime(june_all.year.astype(str) + '-06-30')
june_all['closed_next12'] = (june_all.delistingdt > start) & (june_all.delistingdt <= start + pd.DateOffset(years=1))
ind = june_all.groupby(['year', 'sic2']).agg(n=('permno', 'size'), k=('closed_next12', 'sum')).reset_index()
ind['ind_deals_12m'] = ind.k / ind.n
ind['year'] = ind.year + 1                       # firms at June t-1 -> deals known by June t
df = df.merge(ind[['year', 'sic2', 'ind_deals_12m']], on=['year', 'sic2'], how='left')

# Palepu growth-resource mismatch (yearly medians)
med = lambda c: df.groupby('year')[c].transform('median')
hg, ll, hl = df.sales_growth > med('sales_growth'), df.cash_assets < med('cash_assets'), df.leverage > med('leverage')
have = df[['sales_growth', 'cash_assets', 'leverage']].notna().all(axis=1)
df['mismatch'] = (((hg & ll & hl) | (~hg & ~ll & ~hl)) & have).astype(float).where(have)

CLUES = ['roa', 'roic', 'ind_adj_ret', 'mb', 'tobin_q', 'ebitda_ev', 'sales_growth', 'cash_assets',
         'leverage', 'mismatch', 'log_mktcap', 'log_assets', 'ind_deals_12m', 'ppe_assets']
CONT = [c for c in CLUES if c != 'mismatch']
for c in CONT:
    lo, hi = df.groupby('year')[c].transform(lambda s: s.quantile(.01)), df.groupby('year')[c].transform(lambda s: s.quantile(.99))
    df[c] = df[c].clip(lo, hi)

# ---------- leakage check ----------
res = check_features(df, ['acct_public_date'])
res.append(("Accounts quarter ended before prediction date", (df.datadate > df.pred_date).sum() == 0, f"{(df.datadate > df.pred_date).sum()} rows"))
for name, ok, d in res:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({d})")
assert all(ok for _, ok, _ in res)

keep = ['permno', 'gvkey', 'year', 'pred_date', 'y', 'sic2', 'datadate', 'acct_public_date', 'mktcap_musd'] + CLUES
df[keep].to_parquet('data/clues.parquet', index=False)

# ---------- direction check on DEVELOPMENT years only (<=2014) ----------
dev = df[df.year <= 2014]
out = {'coverage': {}, 'quintiles': {}, 'dev_base_rate': float(dev.y.mean()),
       'acct_lag_days_median': float((df.pred_date - df.datadate).dt.days.median()),
       'rdq_missing_share': float(fq.rdq.isna().mean())}
for c in CLUES:
    out['coverage'][c] = float(df[c].notna().mean())
    d = dev[[c, 'y', 'year']].dropna()
    if c == 'mismatch':
        out['quintiles'][c] = d.groupby(c).y.mean().round(4).tolist()
        continue
    q = d.groupby('year')[c].rank(pct=True).mul(5).clip(upper=4.999).astype(int)
    out['quintiles'][c] = d.groupby(q).y.mean().round(4).tolist()
out['all_core_present'] = float(df[CONT].notna().all(axis=1).mean())
json.dump(out, open('data/clues_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
