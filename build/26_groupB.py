"""Group B clues + test whether they improve the model. Lockbox (2015-2023) never used.

CEO (ExecuComp, S&P 1500 firms from 1992):
  Latest fiscal year whose year-end is >= 6 months before 30 June (proxy statements are due within 4 months).
  ceo_age = age reported for that year + years elapsed since that fiscal year end.
  ceo_tenure = years since the person became CEO (start date is in the past, so public).
  The CEO's departure date is NOT used (it is filled in after the fact).
R&D (Compustat quarterly): trailing 4 published quarters of R&D / total assets, same report-date rule as Group A.

Test: walk-forward, fixed model settings, on tuning years (1995-2004) and checking years (2005-2014).
A clue is kept only if it helps in both periods and the placebo stays at chance.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from framework import dev_folds, check_features, LOCKBOX_YEARS

df = pd.read_parquet('data/clues.parquet')
df['gvkey'] = df.gvkey.astype('string')

# ---------- CEO ----------
ceo = pd.read_parquet('data/raw_ceo.parquet').dropna(subset=['year'])
ceo['fyear'] = ceo.year.astype(int); ceo['gvkey'] = ceo.gvkey.astype('string')
fy = pd.read_parquet('data/raw_funda_dates.parquet'); fy['gvkey'] = fy.gvkey.astype('string')
fy = fy.dropna(subset=['fyear']).assign(fyear=lambda d: d.fyear.astype(int)).drop_duplicates(['gvkey', 'fyear'], keep='last')
ceo = ceo.merge(fy, on=['gvkey', 'fyear'], how='inner')
ceo = ceo.sort_values('age').drop_duplicates(['gvkey', 'fyear'], keep='last')   # one CEO per firm-year
ceo['ceo_public_date'] = ceo.datadate + pd.DateOffset(months=6)
ceo = ceo.sort_values('ceo_public_date')
left = df[df.gvkey.notna()].sort_values('pred_date')
m = pd.merge_asof(left[['permno', 'year', 'gvkey', 'pred_date']],
                  ceo[['gvkey', 'ceo_public_date', 'datadate', 'age', 'becameceo']].rename(columns={'datadate': 'ceo_fye'}),
                  left_on='pred_date', right_on='ceo_public_date', by='gvkey', direction='backward')
too_old = m.ceo_fye < m.pred_date - pd.DateOffset(months=24)
m.loc[too_old, ['ceo_public_date', 'ceo_fye', 'age', 'becameceo']] = pd.NA
m['ceo_age'] = m.age + (m.pred_date - m.ceo_fye).dt.days / 365.25
m['ceo_tenure'] = ((m.pred_date - m.becameceo).dt.days / 365.25).where(lambda s: s >= 0)
df = df.merge(m[['permno', 'year', 'ceo_public_date', 'ceo_age', 'ceo_tenure']], on=['permno', 'year'], how='left')

# ---------- R&D ----------
rd = pd.read_parquet('data/raw_rd.parquet'); rd['gvkey'] = rd.gvkey.astype('string')
rd = rd.sort_values(['gvkey', 'datadate', 'rdq']).drop_duplicates(['gvkey', 'datadate'], keep='last')
rd['public'] = rd.rdq.where(rd.rdq.notna() & (rd.rdq >= rd.datadate), rd.datadate + pd.Timedelta(days=120))
g = rd.groupby('gvkey', sort=False)
ok4 = (rd.datadate - g.datadate.shift(3)).dt.days.between(250, 300)
rd['rd_ttm'] = g.xrdq.transform(lambda s: s.rolling(4, min_periods=1).sum()).where(ok4)
rd.loc[g.xrdq.transform(lambda s: s.notna().rolling(4, min_periods=1).sum()) == 0, 'rd_ttm'] = np.nan
rd['rd_public_date'] = pd.to_datetime(rd['public'].astype('int64').groupby(rd.gvkey, sort=False)
                                      .transform(lambda s: s.rolling(4, min_periods=1).max()))
rd = rd.sort_values('rd_public_date')
m2 = pd.merge_asof(left[['permno', 'year', 'gvkey', 'pred_date']], rd[['gvkey', 'rd_public_date', 'datadate', 'rd_ttm']],
                   left_on='pred_date', right_on='rd_public_date', by='gvkey', direction='backward')
m2.loc[m2.datadate < m2.pred_date - pd.DateOffset(months=15), ['rd_ttm', 'rd_public_date']] = pd.NA
df = df.merge(m2[['permno', 'year', 'rd_public_date', 'rd_ttm']], on=['permno', 'year'], how='left')
for c in ['ceo_age', 'ceo_tenure', 'rd_ttm']:
    df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
df['rd_assets'] = df.rd_ttm / np.exp(df.log_assets)
lo, hi = df.groupby('year').rd_assets.transform(lambda s: s.quantile(.01)), df.groupby('year').rd_assets.transform(lambda s: s.quantile(.99))
df['rd_assets'] = df.rd_assets.clip(lo, hi)

# ---------- leakage checks ----------
res = check_features(df, ['ceo_public_date', 'rd_public_date'])
for name, ok, d in res: print(f"[{'PASS' if ok else 'FAIL'}] {name} ({d})")
assert all(ok for _, ok, _ in res)
df.to_parquet('data/clues_b.parquet', index=False)

# ---------- evaluate ----------
df = df[df.year < LOCKBOX_YEARS.start].reset_index(drop=True)
y = df.y.values
A = ['roa', 'roic', 'ind_adj_ret', 'mb', 'tobin_q', 'ebitda_ev', 'sales_growth', 'cash_assets',
     'leverage', 'log_mktcap', 'log_assets', 'ind_deals_12m', 'ppe_assets']
X = pd.DataFrame({c: df.groupby('year')[c].rank(pct=True) for c in A + ['rd_assets']})
X['mismatch'] = df.mismatch; X['ceo_age'] = df.ceo_age; X['ceo_tenure'] = df.ceo_tenure
base = A + ['mismatch']
VARIANTS = {'Group A': base, '+ CEO': base + ['ceo_age', 'ceo_tenure'], '+ R&D': base + ['rd_assets'],
            '+ both': base + ['ceo_age', 'ceo_tenure', 'rd_assets']}
make = lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=31,
                                              min_samples_leaf=1000, l2_regularization=1.0, random_state=0)
has_ceo = df.ceo_age.notna().values
folds = list(dev_folds(df))
rows = []
for name, cols in VARIANTS.items():
    for T, tr, te in folds:
        p = make().fit(X.loc[tr, cols], y[tr]).predict_proba(X.loc[te, cols])[:, 1]
        d = pd.DataFrame({'s': p, 'y': y[te], 'c': has_ceo[te]})
        sub = d[d.c]
        rows.append(dict(variant=name, year=T, period='tuning' if T <= 2004 else 'checking',
                         auc=roc_auc_score(d.y, d.s), top10=d.nlargest(len(d) // 10, 's').y.mean(),
                         hits100=d.nlargest(100, 's').y.sum(), chance100=100 * d.y.mean(),
                         auc_ceo_firms=roc_auc_score(sub.y, sub.s) if sub.y.nunique() > 1 else np.nan,
                         top10_ceo_firms=sub.nlargest(max(len(sub) // 10, 1), 's').y.mean()))
R = pd.DataFrame(rows)
S = R.groupby(['variant', 'period'])[['auc', 'top10', 'hits100', 'chance100', 'auc_ceo_firms', 'top10_ceo_firms']].mean().round(4)
print(S.to_string())
# year-by-year: in how many years does each addition beat Group A?
piv = R.pivot_table(index='year', columns='variant', values='auc')
wins = {v: dict(tuning=int((piv.loc[:2004, v] > piv.loc[:2004, 'Group A']).sum()),
                checking=int((piv.loc[2005:, v] > piv.loc[2005:, 'Group A']).sum())) for v in VARIANTS if v != 'Group A'}
print("years where AUC beats Group A:", wins)

# placebo for the full variant (answers shuffled within training years), checking years
rng = np.random.default_rng(7); pl = []
for T, tr, te in [f for f in folds if f[0] >= 2005]:
    ys = df.loc[tr].groupby('year').y.transform(lambda s: pd.Series(rng.permutation(s.values), index=s.index)).values
    p = make().fit(X.loc[tr, VARIANTS['+ both']], ys).predict_proba(X.loc[te, VARIANTS['+ both']])[:, 1]
    d = pd.DataFrame({'s': p, 'y': y[te]}); pl.append(dict(auc=roc_auc_score(d.y, d.s), hits100=d.nlargest(100, 's').y.sum(), chance=100 * d.y.mean()))
pl = pd.DataFrame(pl).mean().round(3).to_dict(); print("placebo (+ both):", pl)

# direction check, development years
dev = df[df.year <= 2014]
age_band = pd.cut(dev.ceo_age, [0, 50, 56, 60, 63.5, 66.5, 120], labels=['<50', '50-55', '56-59', '60-63', '64-66', '67+'])
ten_band = pd.cut(dev.ceo_tenure, [-1, 2, 5, 10, 15, 100], labels=['0-2', '3-5', '6-10', '11-15', '16+'])
rdq = dev.groupby('year').rd_assets.rank(pct=True)
rd_band = np.where(dev.rd_assets.isna(), 'none reported', np.where(dev.rd_assets <= 0, 'zero',
                   pd.cut(rdq, [0, 1/3, 2/3, 1], labels=['low', 'mid', 'high']).astype(str)))
shape = dict(age=dev.groupby(age_band, observed=True).y.agg(['mean', 'size']).round(4).reset_index().values.tolist(),
             tenure=dev.groupby(ten_band, observed=True).y.agg(['mean', 'size']).round(4).reset_index().values.tolist(),
             rd=dev.groupby(rd_band).y.agg(['mean', 'size']).round(4).reset_index().values.tolist(),
             ceo_coverage=float(dev.ceo_age.notna().mean()), ceo_coverage_2005_14=float(dev[dev.year >= 2005].ceo_age.notna().mean()),
             rd_coverage=float(dev.rd_assets.notna().mean()))
print(json.dumps(shape, indent=1, default=str))
json.dump(dict(summary=S.reset_index().to_dict(orient='records'), wins=wins, placebo=pl, shape=shape,
               by_year=R.round(4).to_dict(orient='records')), open('data/groupB_summary.json', 'w'), indent=1, default=str)
