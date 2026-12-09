"""Frozen model -> walk-forward predictions for every year 1995-2023 (no re-tuning), plus the second-layer flags.

Each year T: train on all years <= T-1 with the frozen settings (data/frozen_model.json), score year T on 30 June T.
Second-layer flags (rules chosen on 1995-2014 only, see src/61 and src/65):
  fail_flag  = losing money AND < 4 quarters of cash at the current loss rate, OR market cap < $50m and losing money
  rival_12m  = a company in the same 4-digit industry was taken over (deal CLOSED, stock delisted) in the 12 months to 30 June
  layer      = top 100 AND not fail_flag AND rival_12m
Outputs data/predictions_all.parquet and a check that the exam-year hits match data/final_exam.json.
"""
import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

F = json.load(open('data/frozen_model.json'))
df = pd.read_parquet('data/clues_b.parquet'); df = df[df.year.between(1985, 2023)].reset_index(drop=True)
for c in ['rd_assets', 'roa', 'cash_assets', 'mktcap_musd']:
    df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
cols = F['clues']; rk = [c for c in cols if c != 'mismatch']
X = pd.DataFrame({c: df.groupby('year')[c].rank(pct=True) for c in rk}); X['mismatch'] = df.mismatch; X = X[cols]
out = []
for T in range(1995, 2024):
    tr, te = df.index[df.year <= T - 1], df.index[df.year == T]
    assert df.loc[tr, 'pred_date'].max() + pd.DateOffset(months=12) <= df.loc[te, 'pred_date'].min() + pd.Timedelta(days=5)
    p = HistGradientBoostingClassifier(**F['params']).fit(X.loc[tr], df.y[tr]).predict_proba(X.loc[te])[:, 1]
    out.append(df.loc[te, ['permno', 'gvkey', 'year', 'pred_date', 'y', 'mktcap_musd', 'roa', 'cash_assets']].assign(p=p))
    print(T, end=' ', flush=True)
P = pd.concat(out, ignore_index=True)
P['rank'] = P.groupby('year').p.rank(ascending=False, method='first')

# ---- failure screen ----
runway = np.where(P.roa < 0, 4 * P.cash_assets / (-P.roa), np.inf)
P['fail_flag'] = (((P.roa < 0) & (runway < 4)) | ((P.mktcap_musd < 50) & (P.roa < 0))).astype(int)

# ---- rival just bought (closed deals, same 4-digit SIC, 12 months to 30 June) ----
lab = pd.read_parquet('data/labels.parquet')[['permno', 'year', 'siccd']]
P = P.merge(lab, on=['permno', 'year'], how='left')
P['sic4'] = pd.to_numeric(P.siccd, errors='coerce')
dl = pd.read_parquet('data/raw_delistings_all.parquet'); sic = pd.read_parquet('data/raw_last_sic.parquet')
deals = dl[dl.delactiontype == 'MER'][['permno', 'delistingdt']].merge(sic, on='permno')
deals['sic4'] = pd.to_numeric(deals.siccd, errors='coerce')
cnt = []
for T in range(1995, 2024):
    t = pd.Timestamp(f'{T}-06-30')
    c = deals[(deals.delistingdt > t - pd.DateOffset(months=12)) & (deals.delistingdt <= t)].groupby('sic4').size()
    cnt.append(c.rename('rival_n').reset_index().assign(year=T))
P = P.merge(pd.concat(cnt), on=['year', 'sic4'], how='left')
P['rival_n'] = P.rival_n.fillna(0).astype(int)
P['rival_12m'] = (P.rival_n > 0).astype(int)
P['layer'] = ((P['rank'] <= 100) & (P.fail_flag == 0) & (P.rival_12m == 1)).astype(int)
P.drop(columns=['siccd']).to_parquet('data/predictions_all.parquet', index=False)

# ---- consistency check with the final exam ----
ex = P[P.year >= 2015]
hits = ex[ex['rank'] <= 100].groupby('year').y.sum()
ref = pd.DataFrame(json.load(open('data/final_exam.json'))['by_year']).set_index('year').ml_hits100
print("\nexam hits reproduced:", (hits.values == ref.values).all(), hits.mean())
# check dev predictions unchanged
dv = pd.read_parquet('data/dev_predictions.parquet')
m = dv.merge(P[['permno', 'year', 'p']], on=['permno', 'year'], suffixes=('', '_new'))
print("dev predictions identical:", np.allclose(m.p, m.p_new), len(m), len(dv))
for per, (a, z) in {'dev 1995-2014': (1995, 2014), 'exam 2015-2023': (2015, 2023)}.items():
    d = P[P.year.between(a, z)]
    t100, lay = d[d['rank'] <= 100], d[d.layer == 1]
    print(f"{per}: top100 hit {t100.y.mean():.3f} | layer n/yr {len(lay) / d.year.nunique():.1f} hit {lay.y.mean():.3f} "
          f"| zero-hit years in layer {(lay.groupby('year').y.sum().reindex(range(a, z + 1), fill_value=0) == 0).sum()}")
